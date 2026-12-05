import os
import numpy as np
import pandas as pd
import psycopg
import requests
import streamlit as st

st.set_page_config(
    page_title="Treinador Virtual",
    page_icon="🚴",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.0rem;
            padding-bottom: 2rem;
            max-width: 1360px;
        }
        h1 {
            font-size: 1.48rem !important;
            margin-bottom: 0.05rem !important;
        }
        h2 {
            font-size: 1.08rem !important;
            margin-top: 0.45rem !important;
            margin-bottom: 0.35rem !important;
        }
        h3 {
            font-size: 0.95rem !important;
            margin-top: 0.25rem !important;
            margin-bottom: 0.25rem !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.76rem !important;
        }
        [data-testid="stMetricDelta"] {
            font-size: 0.72rem !important;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.06);
            border: 1px solid rgba(128, 128, 128, 0.16);
            padding: 0.5rem 0.7rem;
            border-radius: 0.5rem;
        }
        .info-card {
            background-color: rgba(128, 128, 128, 0.05);
            border: 1px solid rgba(128, 128, 128, 0.16);
            border-radius: 0.55rem;
            padding: 0.7rem 0.85rem;
            margin-bottom: 0.65rem;
        }
        .info-card-title {
            font-size: 0.92rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }
        .info-card-sub {
            font-size: 0.78rem;
            opacity: 0.82;
            margin-top: 0.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 0.86rem;
            padding-top: 0.35rem;
            padding-bottom: 0.35rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_secret_or_env(key: str) -> str:
    val = ""
    try:
        if key in st.secrets:
            val = str(st.secrets[key])
    except Exception:
        val = ""
    if not val:
        val = os.getenv(key, "")
    return val.strip().strip('"').strip("'")


def get_database_url() -> str:
    url = get_secret_or_env("DATABASE_URL")
    if not url:
        st.error("DATABASE_URL não configurada nos Secrets do Streamlit ou variáveis de ambiente.")
        st.stop()
    return url


def trigger_github_sync() -> tuple[bool, str]:
    token = get_secret_or_env("GITHUB_TOKEN")
    if not token:
        return False, "GITHUB_TOKEN não configurado nos Secrets do Streamlit."

    url = "https://api.github.com/repos/saocebri/treinador-virtual/actions/workflows/sync_strava.yml/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    try:
        resp = requests.post(url, headers=headers, json={"ref": "main"}, timeout=15)
    except requests.RequestException as exc:
        return False, f"Falha de rede ao acionar GitHub Actions: {exc}"

    if resp.status_code == 204:
        return True, "Sincronização iniciada na nuvem! Aguarde ~30-45s e toque em Recarregar."
    return False, f"Erro ao acionar GitHub Actions ({resp.status_code}): {resp.text}"


@st.cache_data(ttl=300)
def load_sessions(database_url: str) -> pd.DataFrame:
    query = """
    SELECT
        origem,
        id_externo,
        data_hora_inicio,
        modalidade,
        nome_atividade,
        duracao_seg,
        distancia_m,
        ganho_elev_m,
        fc_media,
        fc_max,
        potencia_media_w,
        potencia_np_w,
        cadencia_media_rpm,
        calorias_kcal,
        carga_treino
    FROM treinos_sessoes
    ORDER BY data_hora_inicio DESC;
    """
    with psycopg.connect(database_url) as conn:
        df = pd.read_sql(query, conn)

    if df.empty:
        return df

    df["data_hora_inicio"] = pd.to_datetime(df["data_hora_inicio"], utc=True, errors="coerce")
    df = df.dropna(subset=["data_hora_inicio"]).copy()
    df["data_hora_sp"] = df["data_hora_inicio"].dt.tz_convert("America/Sao_Paulo")
    df["data"] = df["data_hora_sp"].dt.date
    df["semana"] = df["data_hora_sp"].dt.to_period("W-SUN").apply(lambda r: r.start_time.date())
    df["mes"] = df["data_hora_sp"].dt.to_period("M").astype(str)

    df["distancia_km"] = pd.to_numeric(df["distancia_m"], errors="coerce").fillna(0.0) / 1000.0
    df["duracao_h"] = pd.to_numeric(df["duracao_seg"], errors="coerce").fillna(0.0) / 3600.0
    df["duracao_min"] = pd.to_numeric(df["duracao_seg"], errors="coerce").fillna(0.0) / 60.0
    df["elevacao_m"] = pd.to_numeric(df["ganho_elev_m"], errors="coerce").fillna(0.0)

    for col in [
        "fc_media",
        "fc_max",
        "potencia_media_w",
        "potencia_np_w",
        "cadencia_media_rpm",
        "calorias_kcal",
        "carga_treino",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["vel_media_kmh"] = np.where(
        df["duracao_h"] > 0.05,
        (df["distancia_km"] / df["duracao_h"]).round(1),
        np.nan,
    )

    mask_ef = (df["potencia_media_w"] > 0) & (df["fc_media"] > 0)
    df["eficiencia_w_bpm"] = np.where(
        mask_ef,
        (df["potencia_media_w"] / df["fc_media"]).round(2),
        np.nan,
    )

    df["carga_efetiva"] = df["carga_treino"].fillna((df["duracao_h"] * 50.0).round(1))
    df["nome_limpo"] = df["nome_atividade"].fillna("Sem nome").str.strip()
    df["trajeto_chave"] = df["nome_limpo"].str.lower()

    return df.sort_values("data_hora_sp", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=300)
def load_garmin_health(database_url: str) -> pd.DataFrame:
    query = """
    SELECT
        data,
        sono_total_min,
        sono_profundo_min,
        sono_leve_min,
        sono_rem_min,
        sono_acordado_min,
        sono_score,
        training_readiness_score,
        training_readiness_nivel,
        hrv_media_ms,
        hrv_ultima_noite_ms,
        hrv_status,
        body_battery_max,
        body_battery_min,
        body_battery_carregado,
        body_battery_drenado,
        estresse_medio,
        estresse_max,
        fc_repouso_bpm,
        fc_min_dia_bpm,
        fc_max_dia_bpm,
        spo2_medio,
        respiracao_sono_rpm,
        passos,
        distancia_dia_m,
        calorias_totais_kcal,
        calorias_ativas_kcal,
        vo2max_ciclismo,
        vo2max_corrida,
        peso_kg,
        gordura_corporal_pct,
        massa_muscular_kg
    FROM garmin_saude_diaria
    ORDER BY data DESC;
    """
    try:
        with psycopg.connect(database_url) as conn:
            df_g = pd.read_sql(query, conn)
    except Exception:
        return pd.DataFrame()

    if df_g.empty:
        return df_g

    df_g["data"] = pd.to_datetime(df_g["data"], errors="coerce").dt.date
    df_g = df_g.dropna(subset=["data"]).copy()

    num_cols = [
        "sono_total_min",
        "sono_profundo_min",
        "sono_leve_min",
        "sono_rem_min",
        "sono_acordado_min",
        "sono_score",
        "training_readiness_score",
        "hrv_media_ms",
        "hrv_ultima_noite_ms",
        "body_battery_max",
        "body_battery_min",
        "body_battery_carregado",
        "body_battery_drenado",
        "estresse_medio",
        "estresse_max",
        "fc_repouso_bpm",
        "fc_min_dia_bpm",
        "fc_max_dia_bpm",
        "spo2_medio",
        "respiracao_sono_rpm",
        "passos",
        "distancia_dia_m",
        "calorias_totais_kcal",
        "calorias_ativas_kcal",
        "vo2max_ciclismo",
        "vo2max_corrida",
        "peso_kg",
        "gordura_corporal_pct",
        "massa_muscular_kg",
    ]
    for col in num_cols:
        if col in df_g.columns:
            df_g[col] = pd.to_numeric(df_g[col], errors="coerce")

    df_g["sono_horas"] = (df_g["sono_total_min"] / 60.0).round(2)
    df_g["distancia_dia_km"] = (df_g["distancia_dia_m"].fillna(0.0) / 1000.0).round(2)
    return df_g.sort_values("data", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=300)
def load_garmin_activities(database_url: str) -> pd.DataFrame:
    query = """
    SELECT
        id_garmin,
        data_hora_inicio,
        modalidade,
        nome_atividade,
        duracao_seg,
        distancia_m,
        ganho_elev_m,
        fc_media,
        fc_max,
        potencia_media_w,
        potencia_np_w,
        cadencia_media_rpm,
        calorias_kcal,
        training_load_garmin,
        aerobic_training_effect,
        anaerobic_training_effect,
        vo2max_estimado,
        tempo_recuperacao_horas
    FROM garmin_atividades
    ORDER BY data_hora_inicio DESC;
    """
    try:
        with psycopg.connect(database_url) as conn:
            df_a = pd.read_sql(query, conn)
    except Exception:
        return pd.DataFrame()

    if df_a.empty:
        return df_a

    df_a["data_hora_inicio"] = pd.to_datetime(df_a["data_hora_inicio"], utc=True, errors="coerce")
    df_a = df_a.dropna(subset=["data_hora_inicio"]).copy()
    df_a["data_hora_sp"] = df_a["data_hora_inicio"].dt.tz_convert("America/Sao_Paulo")
    df_a["distancia_km"] = (pd.to_numeric(df_a["distancia_m"], errors="coerce").fillna(0.0) / 1000.0).round(2)
    df_a["duracao_min"] = (pd.to_numeric(df_a["duracao_seg"], errors="coerce").fillna(0.0) / 60.0).round(0)
    return df_a.sort_values("data_hora_sp", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=300)
def load_body_composition(database_url: str) -> pd.DataFrame:
    query = """
    SELECT
        data_hora_medicao,
        origem,
        pontuacao_corporal,
        peso_kg,
        peso_alvo_kg,
        gordura_corporal_kg,
        gordura_corporal_pct,
        musculo_esqueletico_kg,
        musculo_esqueletico_pct,
        massa_muscular_kg,
        massa_muscular_pct,
        agua_corporal_kg,
        agua_corporal_pct,
        proteina_kg,
        proteina_pct,
        sal_inorganico_kg,
        sal_inorganico_pct,
        imc,
        grau_gordura_visceral,
        taxa_metabolica_basal_kcal,
        peso_livre_gordura_kg,
        gordura_subcutanea_pct,
        smi,
        idade_corporal,
        whr,
        segmentar_json,
        impedancia_json
    FROM composicao_corporal
    ORDER BY data_hora_medicao DESC;
    """
    try:
        with psycopg.connect(database_url) as conn:
            df_c = pd.read_sql(query, conn)
    except Exception:
        return pd.DataFrame()

    if df_c.empty:
        return df_c

    df_c["data_hora_medicao"] = pd.to_datetime(df_c["data_hora_medicao"], utc=True, errors="coerce")
    df_c = df_c.dropna(subset=["data_hora_medicao"]).copy()
    df_c["data_hora_sp"] = df_c["data_hora_medicao"].dt.tz_convert("America/Sao_Paulo")
    df_c["data"] = df_c["data_hora_sp"].dt.date

    num_cols = [
        "pontuacao_corporal",
        "peso_kg",
        "peso_alvo_kg",
        "gordura_corporal_kg",
        "gordura_corporal_pct",
        "musculo_esqueletico_kg",
        "musculo_esqueletico_pct",
        "massa_muscular_kg",
        "massa_muscular_pct",
        "agua_corporal_kg",
        "agua_corporal_pct",
        "proteina_kg",
        "proteina_pct",
        "sal_inorganico_kg",
        "sal_inorganico_pct",
        "imc",
        "grau_gordura_visceral",
        "taxa_metabolica_basal_kcal",
        "peso_livre_gordura_kg",
        "gordura_subcutanea_pct",
        "smi",
        "idade_corporal",
        "whr",
    ]
    for col in num_cols:
        if col in df_c.columns:
            df_c[col] = pd.to_numeric(df_c[col], errors="coerce")

    return df_c.sort_values("data_hora_sp", ascending=False).reset_index(drop=True)


def compute_load_series(df_all: pd.DataFrame) -> pd.DataFrame:
    if df_all.empty:
        return pd.DataFrame()

    daily = (
        df_all.groupby("data", as_index=False)["carga_efetiva"]
        .sum()
        .sort_values("data")
    )
    full_idx = pd.date_range(start=daily["data"].min(), end=daily["data"].max(), freq="D")
    s = (
        daily.set_index(pd.to_datetime(daily["data"]))["carga_efetiva"]
        .reindex(full_idx, fill_value=0.0)
    )

    ctl = s.ewm(span=42, adjust=False).mean()
    atl = s.ewm(span=7, adjust=False).mean()
    tsb = ctl.shift(1).fillna(0.0) - atl.shift(1).fillna(0.0)

    return pd.DataFrame(
        {
            "data": full_idx.date,
            "carga_dia": s.values.round(1),
            "ctl": ctl.values.round(1),
            "atl": atl.values.round(1),
            "tsb": tsb.values.round(1),
        }
    )


def fmt_delta(curr: float, prev: float, suffix: str = "", dec: int = 1) -> str | None:
    if prev is None or pd.isna(prev) or prev == 0 or pd.isna(curr):
        return None
    diff = curr - prev
    pct = (diff / abs(prev)) * 100
    sinal = "+" if diff >= 0 else ""
    return f"{sinal}{diff:,.{dec}f}{suffix} ({sinal}{pct:.0f}% vs ant.)"


def fmt_val(val: float, suffix: str = "", dec: int = 0, fallback: str = "—") -> str:
    if val is None or pd.isna(val):
        return fallback
    return f"{val:,.{dec}f}{suffix}"


def avaliar_evolucao_treino(treino_row: pd.Series, ref_df: pd.DataFrame) -> tuple[str, list[str]]:
    """Compara um treino selecionado contra passagens anteriores no mesmo trajeto."""
    if ref_df.empty:
        return (
            "Primeira ocorrência registrada neste trajeto",
            ["Não há treinos anteriores no mesmo trajeto para comparar evolução."],
        )

    pontos = 0
    sinais: list[str] = []

    vel_t = treino_row.get("vel_media_kmh")
    vel_ref = ref_df["vel_media_kmh"].mean()
    if pd.notna(vel_t) and pd.notna(vel_ref) and vel_ref > 0:
        diff_vel = vel_t - vel_ref
        pct_vel = (diff_vel / vel_ref) * 100
        if diff_vel > 0.2:
            pontos += 1
            sinais.append(f"Velocidade {diff_vel:+.1f} km/h ({pct_vel:+.1f}%) acima da média anterior ({vel_ref:.1f} km/h).")
        elif diff_vel < -0.2:
            pontos -= 1
            sinais.append(f"Velocidade {diff_vel:+.1f} km/h ({pct_vel:+.1f}%) abaixo da média anterior ({vel_ref:.1f} km/h).")
        else:
            sinais.append(f"Velocidade estável em relação à média anterior ({vel_t:.1f} vs {vel_ref:.1f} km/h).")

    ef_t = treino_row.get("eficiencia_w_bpm")
    ef_ref = ref_df["eficiencia_w_bpm"].mean()
    if pd.notna(ef_t) and pd.notna(ef_ref) and ef_ref > 0:
        diff_ef = ef_t - ef_ref
        pct_ef = (diff_ef / ef_ref) * 100
        if diff_ef > 0.03:
            pontos += 1
            sinais.append(f"Eficiência W/bpm {diff_ef:+.2f} ({pct_ef:+.1f}%) superior à média anterior ({ef_ref:.2f}).")
        elif diff_ef < -0.03:
            pontos -= 1
            sinais.append(f"Eficiência W/bpm {diff_ef:+.2f} ({pct_ef:+.1f}%) inferior à média anterior ({ef_ref:.2f}).")
        else:
            sinais.append(f"Eficiência W/bpm alinhada à média anterior ({ef_t:.2f} vs {ef_ref:.2f}).")

    pot_t = treino_row.get("potencia_media_w")
    pot_ref = ref_df["potencia_media_w"].mean()
    if pd.notna(pot_t) and pd.notna(pot_ref) and pot_ref > 0:
        diff_pot = pot_t - pot_ref
        pct_pot = (diff_pot / pot_ref) * 100
        sinais.append(f"Potência média de {pot_t:.0f} W vs {pot_ref:.0f} W ({pct_pot:+.1f}%) na média anterior.")

    fc_t = treino_row.get("fc_media")
    fc_ref = ref_df["fc_media"].mean()
    if pd.notna(fc_t) and pd.notna(fc_ref) and fc_ref > 0:
        diff_fc = fc_t - fc_ref
        if diff_fc <= -2.0:
            pontos += 1
            sinais.append(f"FC média {diff_fc:+.0f} bpm menor que a média anterior ({fc_ref:.0f} bpm).")
        elif diff_fc >= 3.0:
            pontos -= 1
            sinais.append(f"FC média {diff_fc:+.0f} bpm acima da média anterior ({fc_ref:.0f} bpm).")
        else:
            sinais.append(f"FC média próxima à média anterior ({fc_t:.0f} vs {fc_ref:.0f} bpm).")

    if pontos >= 1:
        veredito = "Evoluiu em relação ao histórico do trajeto"
    elif pontos <= -1:
        veredito = "Abaixo da média do trajeto (possível fadiga, vento/terreno ou giro leve)"
    else:
        veredito = "Desempenho consistente / estável no trajeto"

    return veredito, sinais


# Cabeçalho enxuto com disparo remoto e recarga de tela
col_h1, col_h2, col_h3 = st.columns([4.4, 1.4, 1.1])
with col_h1:
    st.title("🚴 Treinador Virtual")
    st.caption("Painel em cards · Neon PostgreSQL + Strava + Garmin Forerunner 965 + Relaxmedic")
with col_h2:
    st.write("")
    if st.button("🔄 Sincronizar Nuvem", use_container_width=True):
        ok, msg = trigger_github_sync()
        if ok:
            st.toast(msg, icon="✅")
            st.cache_data.clear()
        else:
            st.error(msg)
with col_h3:
    st.write("")
    if st.button("↻ Recarregar", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

db_url = get_database_url()
df = load_sessions(db_url)
df_garmin_saude = load_garmin_health(db_url)
df_garmin_ativ = load_garmin_activities(db_url)
df_comp = load_body_composition(db_url)

if df.empty and df_garmin_saude.empty and df_comp.empty:
    st.warning("Nenhuma sessão ou medição encontrada no banco.")
    st.stop()

# Barra de filtros compacta no topo
f1, f2, f3 = st.columns([2.2, 3.3, 2.5])

periodo_map = {
    "Últimos 14 dias": 14,
    "Últimos 30 dias": 30,
    "Últimos 90 dias": 90,
    "Últimos 365 dias": 365,
    "Todo o histórico": None,
}

with f1:
    periodo_label = st.selectbox("Período", list(periodo_map.keys()), index=1)

modalidades_all = sorted(df["modalidade"].dropna().unique().tolist()) if not df.empty else []
with f2:
    modalidades_sel = st.multiselect(
        "Modalidades",
        options=modalidades_all,
        default=modalidades_all,
        placeholder="Todas as modalidades",
    )

with f3:
    busca_nome = st.text_input("Buscar atividade", placeholder="Ex.: longão, estrada, giro...")

hoje_sp = pd.Timestamp.now(tz="America/Sao_Paulo").date()
dias = periodo_map[periodo_label]

df_base_mod = df.copy()
if modalidades_sel and not df_base_mod.empty:
    df_base_mod = df_base_mod[df_base_mod["modalidade"].isin(modalidades_sel)]

if dias is not None and not df_base_mod.empty:
    data_ini = hoje_sp - pd.Timedelta(days=dias)
    data_prev_ini = data_ini - pd.Timedelta(days=dias)
    df_filt = df_base_mod[df_base_mod["data"] >= data_ini].copy()
    df_prev = df_base_mod[
        (df_base_mod["data"] >= data_prev_ini) & (df_base_mod["data"] < data_ini)
    ].copy()
else:
    df_filt = df_base_mod.copy()
    df_prev = pd.DataFrame(columns=df_base_mod.columns)

if busca_nome.strip() and not df_filt.empty:
    termo = busca_nome.strip().lower()
    df_filt = df_filt[
        df_filt["nome_atividade"].fillna("").str.lower().str.contains(termo, regex=False)
    ]

tab_dash, tab_evol, tab_perf, tab_comp, tab_saude, tab_bio, tab_query = st.tabs(
    [
        "📊 Dashboard",
        "📈 Evolução & Carga",
        "⚡ Potência, FC & Eficiência",
        "⚖️ Comparativo",
        "💤 Saúde & Recuperação",
        "🧬 Composição Corporal",
        "🔎 Consulta & Histórico",
    ]
)

# ==============================================================================
# ABA 1: DASHBOARD
# ==============================================================================
with tab_dash:
    if df_filt.empty:
        st.info("Nenhuma sessão encontrada no filtro atual.")
    else:
        k1, k2, k3, k4, k5, k6 = st.columns(6)

        dist_atual = float(df_filt["distancia_km"].sum())
        dist_ant = float(df_prev["distancia_km"].sum()) if not df_prev.empty else np.nan

        tempo_atual = float(df_filt["duracao_h"].sum())
        tempo_ant = float(df_prev["duracao_h"].sum()) if not df_prev.empty else np.nan

        elev_atual = float(df_filt["elevacao_m"].sum())
        elev_ant = float(df_prev["elevacao_m"].sum()) if not df_prev.empty else np.nan

        sess_atual = int(len(df_filt))
        sess_ant = int(len(df_prev)) if not df_prev.empty else np.nan

        pot_atual = float(df_filt["potencia_media_w"].mean()) if df_filt["potencia_media_w"].notna().any() else np.nan
        pot_ant = float(df_prev["potencia_media_w"].mean()) if (not df_prev.empty and df_prev["potencia_media_w"].notna().any()) else np.nan

        fc_atual = float(df_filt["fc_media"].mean()) if df_filt["fc_media"].notna().any() else np.nan
        fc_ant = float(df_prev["fc_media"].mean()) if (not df_prev.empty and df_prev["fc_media"].notna().any()) else np.nan

        k1.metric("Distância", f"{dist_atual:,.1f} km", fmt_delta(dist_atual, dist_ant, " km", 1))
        k2.metric("Tempo", f"{tempo_atual:,.1f} h", fmt_delta(tempo_atual, tempo_ant, " h", 1))
        k3.metric("Altimetria", f"{elev_atual:,.0f} m", fmt_delta(elev_atual, elev_ant, " m", 0))
        k4.metric("Sessões", f"{sess_atual}", fmt_delta(sess_atual, sess_ant, "", 0))
        k5.metric("Potência Méd.", fmt_val(pot_atual, " W", 0), fmt_delta(pot_atual, pot_ant, " W", 0))
        k6.metric("FC Média", fmt_val(fc_atual, " bpm", 0), fmt_delta(fc_atual, fc_ant, " bpm", 0))

        st.subheader("Resumo por modalidade")
        mod_res = (
            df_filt.groupby("modalidade", as_index=False)
            .agg(
                sessoes=("id_externo", "count"),
                km=("distancia_km", "sum"),
                horas=("duracao_h", "sum"),
                elev=("elevacao_m", "sum"),
            )
            .sort_values("horas", ascending=False)
        )
        cols_mod = st.columns(min(4, max(1, len(mod_res))))
        for idx, (_, row) in enumerate(mod_res.iterrows()):
            with cols_mod[idx % len(cols_mod)]:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div class="info-card-title">{row['modalidade']}</div>
                        <div><strong>{row['km']:,.1f} km</strong> · <strong>{row['horas']:,.1f} h</strong></div>
                        <div class="info-card-sub">{int(row['sessoes'])} sessões · {row['elev']:,.0f} m elevação</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.subheader("Últimas sessões")
        ultimas = df_filt[
            [
                "data_hora_sp",
                "modalidade",
                "nome_atividade",
                "distancia_km",
                "duracao_h",
                "elevacao_m",
                "potencia_media_w",
                "fc_media",
            ]
        ].head(8).copy()
        ultimas["Data"] = ultimas["data_hora_sp"].dt.strftime("%d/%m %H:%M")
        ultimas = ultimas.drop(columns=["data_hora_sp"]).rename(
            columns={
                "modalidade": "Modalidade",
                "nome_atividade": "Atividade",
                "distancia_km": "Dist. (km)",
                "duracao_h": "Tempo (h)",
                "elevacao_m": "Elev. (m)",
                "potencia_media_w": "Pot. (W)",
                "fc_media": "FC (bpm)",
            }
        )
        ultimas = ultimas[["Data", "Modalidade", "Atividade", "Dist. (km)", "Tempo (h)", "Elev. (m)", "Pot. (W)", "FC (bpm)"]]
        ultimas["Dist. (km)"] = ultimas["Dist. (km)"].round(1)
        ultimas["Tempo (h)"] = ultimas["Tempo (h)"].round(2)
        ultimas["Elev. (m)"] = ultimas["Elev. (m)"].round(0)
        st.dataframe(ultimas, use_container_width=True, hide_index=True, height=270)


# ==============================================================================
# ABA 2: EVOLUÇÃO & CARGA
# ==============================================================================
with tab_evol:
    if df_filt.empty:
        st.info("Nenhuma sessão encontrada no filtro atual.")
    else:
        st.subheader("Evolução vs. período anterior")
        ev1, ev2, ev3, ev4 = st.columns(4)

        dist_atual = float(df_filt["distancia_km"].sum())
        dist_ant = float(df_prev["distancia_km"].sum()) if not df_prev.empty else np.nan
        tempo_atual = float(df_filt["duracao_h"].sum())
        tempo_ant = float(df_prev["duracao_h"].sum()) if not df_prev.empty else np.nan
        elev_atual = float(df_filt["elevacao_m"].sum())
        elev_ant = float(df_prev["elevacao_m"].sum()) if not df_prev.empty else np.nan
        carga_atual = float(df_filt["carga_efetiva"].sum())
        carga_ant = float(df_prev["carga_efetiva"].sum()) if not df_prev.empty else np.nan

        ev1.metric("Distância (km)", f"{dist_atual:,.1f} km", fmt_delta(dist_atual, dist_ant, " km", 1))
        ev2.metric("Tempo (h)", f"{tempo_atual:,.1f} h", fmt_delta(tempo_atual, tempo_ant, " h", 1))
        ev3.metric("Elevação (m)", f"{elev_atual:,.0f} m", fmt_delta(elev_atual, elev_ant, " m", 0))
        ev4.metric("Carga Acumulada", f"{carga_atual:,.0f}", fmt_delta(carga_atual, carga_ant, "", 0))

        st.subheader("Estado de carga e recuperação")
        load_df = compute_load_series(df_base_mod)
        if not load_df.empty:
            ult_carga = load_df.iloc[-1]
            ctl_val = float(ult_carga["ctl"])
            atl_val = float(ult_carga["atl"])
            tsb_val = float(ult_carga["tsb"])

            if tsb_val > 5:
                status_tsb = "Prontidão / Frescor"
            elif tsb_val >= -15:
                status_tsb = "Carga produtiva"
            else:
                status_tsb = "Fadiga elevada"

            c_l1, c_l2, c_l3, c_l4 = st.columns(4)
            c_l1.metric("CTL (Base ~42d)", f"{ctl_val:.1f}", "Tendência de longo prazo")
            c_l2.metric("ATL (Aguda ~7d)", f"{atl_val:.1f}", "Fadiga dos últimos dias")
            c_l3.metric("TSB (Equilíbrio)", f"{tsb_val:+.1f}", status_tsb)
            c_l4.metric("Carga do último dia", f"{float(ult_carga['carga_dia']):.0f}", f"Data: {ult_carga['data']}")

        st.subheader("Últimas semanas (cards)")
        sem_res = (
            df_filt.groupby("semana", as_index=False)
            .agg(
                sessoes=("id_externo", "count"),
                km=("distancia_km", "sum"),
                horas=("duracao_h", "sum"),
                elev=("elevacao_m", "sum"),
                carga=("carga_efetiva", "sum"),
            )
            .sort_values("semana", ascending=False)
            .head(8)
        )
        cols_sem = st.columns(4)
        for idx, (_, row) in enumerate(sem_res.iterrows()):
            with cols_sem[idx % 4]:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div class="info-card-title">Semana de {row['semana']}</div>
                        <div><strong>{row['km']:,.1f} km</strong> · <strong>{row['horas']:,.1f} h</strong></div>
                        <div class="info-card-sub">{int(row['sessoes'])} treinos · {row['elev']:,.0f} m · Carga {row['carga']:,.0f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ==============================================================================
# ABA 3: POTÊNCIA, FC & EFICIÊNCIA
# ==============================================================================
with tab_perf:
    if df_filt.empty:
        st.info("Sem dados de performance no filtro atual.")
    else:
        st.subheader("Indicadores gerais e evolução")
        p1, p2, p3, p4, p5 = st.columns(5)

        pot_med_curr = df_filt["potencia_media_w"].mean()
        pot_med_prev = df_prev["potencia_media_w"].mean() if not df_prev.empty else np.nan

        pot_np_curr = df_filt["potencia_np_w"].mean()
        pot_np_prev = df_prev["potencia_np_w"].mean() if not df_prev.empty else np.nan

        ef_curr = df_filt["eficiencia_w_bpm"].mean()
        ef_prev = df_prev["eficiencia_w_bpm"].mean() if not df_prev.empty else np.nan

        fc_med_curr = df_filt["fc_media"].mean()
        fc_med_prev = df_prev["fc_media"].mean() if not df_prev.empty else np.nan

        cad_valid = df_filt["cadencia_media_rpm"].dropna()
        cad_prev_valid = df_prev["cadencia_media_rpm"].dropna() if not df_prev.empty else pd.Series(dtype=float)

        p1.metric("Potência Média", fmt_val(pot_med_curr, " W", 0), fmt_delta(pot_med_curr, pot_med_prev, " W", 0))
        p2.metric("Potência NP Média", fmt_val(pot_np_curr, " W", 0), fmt_delta(pot_np_curr, pot_np_prev, " W", 0))
        p3.metric("Eficiência (W/bpm)", fmt_val(ef_curr, "", 2), fmt_delta(ef_curr, ef_prev, "", 2))
        p4.metric("FC Média", fmt_val(fc_med_curr, " bpm", 0), fmt_delta(fc_med_curr, fc_med_prev, " bpm", 0))

        if not cad_valid.empty:
            cad_avg = float(cad_valid.mean())
            cad_min = float(cad_valid.min())
            cad_max = float(cad_valid.max())
            cad_prev_avg = float(cad_prev_valid.mean()) if not cad_prev_valid.empty else np.nan
            p5.metric(
                "Cadência Média",
                f"{cad_avg:.0f} rpm",
                fmt_delta(cad_avg, cad_prev_avg, " rpm", 0) or f"Mín {cad_min:.0f} · Máx {cad_max:.0f} rpm",
            )
            p5.caption(f"Mín: {cad_min:.0f} rpm | Méd: {cad_avg:.0f} rpm | Máx: {cad_max:.0f} rpm")
        else:
            p5.metric("Cadência Média", "—")

        st.subheader("Performance e cadência por modalidade (cards)")
        resumo_mod = (
            df_filt.groupby("modalidade", as_index=False)
            .agg(
                sessoes=("id_externo", "count"),
                pot_media=("potencia_media_w", "mean"),
                pot_max=("potencia_media_w", "max"),
                fc_media=("fc_media", "mean"),
                ef_media=("eficiencia_w_bpm", "mean"),
                cad_min=("cadencia_media_rpm", "min"),
                cad_media=("cadencia_media_rpm", "mean"),
                cad_max=("cadencia_media_rpm", "max"),
            )
            .sort_values("sessoes", ascending=False)
        )

        if not resumo_mod.empty:
            cols_pm = st.columns(min(3, max(1, len(resumo_mod))))
            for idx, (_, r) in enumerate(resumo_mod.iterrows()):
                with cols_pm[idx % len(cols_pm)]:
                    cad_txt = (
                        f"Mín {r['cad_min']:.0f} · Méd {r['cad_media']:.0f} · Máx {r['cad_max']:.0f} rpm"
                        if pd.notna(r["cad_media"])
                        else "Sem cadência"
                    )
                    st.markdown(
                        f"""
                        <div class="info-card">
                            <div class="info-card-title">{r['modalidade']} ({int(r['sessoes'])} sessões)</div>
                            <div>Pot. Méd: <strong>{fmt_val(r['pot_media'], ' W', 0)}</strong> · Máx: <strong>{fmt_val(r['pot_max'], ' W', 0)}</strong></div>
                            <div>FC Méd: <strong>{fmt_val(r['fc_media'], ' bpm', 0)}</strong> · Eficiência: <strong>{fmt_val(r['ef_media'], '', 2)}</strong> W/bpm</div>
                            <div class="info-card-sub">Cadência: {cad_txt}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# ==============================================================================
# ABA 4: COMPARATIVO (Períodos customizados OU 1 treino vs mesmo trajeto)
# ==============================================================================
with tab_comp:
    if df_base_mod.empty:
        st.info("Nenhum treino disponível para comparação.")
    else:
        modo_comp = st.radio(
            "Tipo de comparativo",
            options=["Comparar dois períodos", "Consultar 1 treino vs. mesmo trajeto"],
            horizontal=True,
        )

        if modo_comp == "Comparar dois períodos":
            data_min_db = df_base_mod["data"].min()
            data_max_db = df_base_mod["data"].max()

            p_col1, p_col2, p_col3 = st.columns([2.2, 2.9, 2.9])
            with p_col1:
                atalho_comp = st.selectbox(
                    "Atalho de período",
                    options=["Últimos 7d vs 7d ant.", "Últimos 14d vs 14d ant.", "Últimos 30d vs 30d ant.", "Datas personalizadas"],
                    index=0,
                )

            if atalho_comp == "Últimos 7d vs 7d ant.":
                a_ini, a_fim = hoje_sp - pd.Timedelta(days=7), hoje_sp
                b_ini, b_fim = hoje_sp - pd.Timedelta(days=14), hoje_sp - pd.Timedelta(days=7)
            elif atalho_comp == "Últimos 14d vs 14d ant.":
                a_ini, a_fim = hoje_sp - pd.Timedelta(days=14), hoje_sp
                b_ini, b_fim = hoje_sp - pd.Timedelta(days=28), hoje_sp - pd.Timedelta(days=14)
            elif atalho_comp == "Últimos 30d vs 30d ant.":
                a_ini, a_fim = hoje_sp - pd.Timedelta(days=30), hoje_sp
                b_ini, b_fim = hoje_sp - pd.Timedelta(days=60), hoje_sp - pd.Timedelta(days=30)
            else:
                a_ini, a_fim = hoje_sp - pd.Timedelta(days=15), hoje_sp
                b_ini, b_fim = hoje_sp - pd.Timedelta(days=30), hoje_sp - pd.Timedelta(days=15)

            with p_col2:
                st.markdown("**Período A (Atual / Referência)**")
                a_dates = st.date_input(
                    "Intervalo A",
                    value=(max(data_min_db, a_ini), min(data_max_db, a_fim)),
                    min_value=data_min_db,
                    max_value=data_max_db,
                    disabled=(atalho_comp != "Datas personalizadas"),
                    key="comp_a_dates",
                )
            with p_col3:
                st.markdown("**Período B (Base de comparação)**")
                b_dates = st.date_input(
                    "Intervalo B",
                    value=(max(data_min_db, b_ini), min(data_max_db, b_fim)),
                    min_value=data_min_db,
                    max_value=data_max_db,
                    disabled=(atalho_comp != "Datas personalizadas"),
                    key="comp_b_dates",
                )

            if isinstance(a_dates, tuple) and len(a_dates) == 2:
                d_a_ini, d_a_fim = a_dates
            else:
                d_a_ini = d_a_fim = a_dates if not isinstance(a_dates, tuple) else a_dates[0]

            if isinstance(b_dates, tuple) and len(b_dates) == 2:
                d_b_ini, d_b_fim = b_dates
            else:
                d_b_ini = d_b_fim = b_dates if not isinstance(b_dates, tuple) else b_dates[0]

            df_a = df_base_mod[(df_base_mod["data"] >= d_a_ini) & (df_base_mod["data"] <= d_a_fim)]
            df_b = df_base_mod[(df_base_mod["data"] >= d_b_ini) & (df_base_mod["data"] <= d_b_fim)]

            st.caption(
                f"Período A: {d_a_ini} a {d_a_fim} ({len(df_a)} treinos) · "
                f"Período B: {d_b_ini} a {d_b_fim} ({len(df_b)} treinos)"
            )

            m1, m2, m3, m4 = st.columns(4)
            a_km, b_km = float(df_a["distancia_km"].sum()), float(df_b["distancia_km"].sum())
            a_h, b_h = float(df_a["duracao_h"].sum()), float(df_b["duracao_h"].sum())
            a_el, b_el = float(df_a["elevacao_m"].sum()), float(df_b["elevacao_m"].sum())
            a_cg, b_cg = float(df_a["carga_efetiva"].sum()), float(df_b["carga_efetiva"].sum())

            m1.metric("Distância (A vs B)", f"{a_km:,.1f} km", fmt_delta(a_km, b_km, " km", 1))
            m1.caption(f"Período B: {b_km:,.1f} km")

            m2.metric("Tempo (A vs B)", f"{a_h:,.1f} h", fmt_delta(a_h, b_h, " h", 1))
            m2.caption(f"Período B: {b_h:,.1f} h")

            m3.metric("Altimetria (A vs B)", f"{a_el:,.0f} m", fmt_delta(a_el, b_el, " m", 0))
            m3.caption(f"Período B: {b_el:,.0f} m")

            m4.metric("Carga Total (A vs B)", f"{a_cg:,.0f}", fmt_delta(a_cg, b_cg, "", 0))
            m4.caption(f"Período B: {b_cg:,.0f}")

            n1, n2, n3, n4 = st.columns(4)
            a_pot, b_pot = float(df_a["potencia_media_w"].mean()), float(df_b["potencia_media_w"].mean())
            a_fc, b_fc = float(df_a["fc_media"].mean()), float(df_b["fc_media"].mean())
            a_ef, b_ef = float(df_a["eficiencia_w_bpm"].mean()), float(df_b["eficiencia_w_bpm"].mean())
            a_cad, b_cad = float(df_a["cadencia_media_rpm"].mean()), float(df_b["cadencia_media_rpm"].mean())

            n1.metric("Potência Méd.", fmt_val(a_pot, " W", 0), fmt_delta(a_pot, b_pot, " W", 0))
            n1.caption(f"Período B: {fmt_val(b_pot, ' W', 0)}")

            n2.metric("FC Média", fmt_val(a_fc, " bpm", 0), fmt_delta(a_fc, b_fc, " bpm", 0))
            n2.caption(f"Período B: {fmt_val(b_fc, ' bpm', 0)}")

            n3.metric("Eficiência (W/bpm)", fmt_val(a_ef, "", 2), fmt_delta(a_ef, b_ef, "", 2))
            n3.caption(f"Período B: {fmt_val(b_ef, '', 2)}")

            n4.metric("Cadência Méd.", fmt_val(a_cad, " rpm", 0), fmt_delta(a_cad, b_cad, " rpm", 0))
            n4.caption(f"Período B: {fmt_val(b_cad, ' rpm', 0)}")

        else:
            opcoes_idx = df_base_mod.index.tolist()

            def format_treino(i: int) -> str:
                r = df_base_mod.loc[i]
                dt_str = r["data_hora_sp"].strftime("%d/%m/%Y %H:%M")
                return f"{dt_str} · [{r['modalidade']}] {r['nome_limpo']} ({r['distancia_km']:.1f} km)"

            s_col1, s_col2 = st.columns([3.5, 1.5])
            with s_col1:
                idx_sel = st.selectbox(
                    "Escolha 1 treino para consultar e comparar",
                    options=opcoes_idx,
                    format_func=format_treino,
                    index=0,
                )
            with s_col2:
                criterio_trajeto = st.selectbox(
                    "Critério de mesmo trajeto",
                    options=["Mesmo nome exato", "Nome similar ou mesma distância (±15%)"],
                    index=0,
                )

            treino = df_base_mod.loc[idx_sel]

            anteriores = df_base_mod[
                (df_base_mod["data_hora_sp"] < treino["data_hora_sp"])
                & (df_base_mod["modalidade"] == treino["modalidade"])
            ].copy()

            if criterio_trajeto == "Mesmo nome exato":
                mesmo_trajeto = anteriores[anteriores["trajeto_chave"] == treino["trajeto_chave"]].copy()
            else:
                dist_ref = float(treino["distancia_km"])
                if dist_ref > 0:
                    mesmo_trajeto = anteriores[
                        (anteriores["trajeto_chave"] == treino["trajeto_chave"])
                        | (
                            (anteriores["distancia_km"] >= dist_ref * 0.85)
                            & (anteriores["distancia_km"] <= dist_ref * 1.15)
                        )
                    ].copy()
                else:
                    mesmo_trajeto = anteriores[anteriores["trajeto_chave"] == treino["trajeto_chave"]].copy()

            mesmo_trajeto = mesmo_trajeto.sort_values("data_hora_sp", ascending=False).reset_index(drop=True)

            st.subheader("Treino selecionado")
            t1, t2, t3, t4, t5, t6 = st.columns(6)
            t1.metric("Distância", f"{treino['distancia_km']:.2f} km")
            t2.metric("Tempo", f"{treino['duracao_min']:.0f} min", f"{treino['duracao_h']:.2f} h")
            t3.metric("Vel. Média", fmt_val(treino["vel_media_kmh"], " km/h", 1))
            t4.metric("Elevação", f"{treino['elevacao_m']:.0f} m")
            t5.metric("Potência Méd.", fmt_val(treino["potencia_media_w"], " W", 0), f"NP: {fmt_val(treino['potencia_np_w'], ' W', 0)}")
            t6.metric("FC / Eficiência", fmt_val(treino["fc_media"], " bpm", 0), f"W/bpm: {fmt_val(treino['eficiencia_w_bpm'], '', 2)}")

            cad_t_txt = fmt_val(treino["cadencia_media_rpm"], " rpm", 0)
            carga_t_txt = fmt_val(treino["carga_efetiva"], "", 0)
            st.caption(
                f"Data/hora: {treino['data_hora_sp'].strftime('%d/%m/%Y %H:%M')} · "
                f"Modalidade: {treino['modalidade']} · Cadência média: {cad_t_txt} · Carga: {carga_t_txt}"
            )

            veredito, detalhes_evo = avaliar_evolucao_treino(treino, mesmo_trajeto)

            st.subheader("Evolução vs. histórico no mesmo trajeto")
            if mesmo_trajeto.empty:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div class="info-card-title">{veredito}</div>
                        <div class="info-card-sub">{detalhes_evo[0]}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                ultima_passagem = mesmo_trajeto.iloc[0]
                media_vel_ant = mesmo_trajeto["vel_media_kmh"].mean()
                media_pot_ant = mesmo_trajeto["potencia_media_w"].mean()
                media_ef_ant = mesmo_trajeto["eficiencia_w_bpm"].mean()
                media_fc_ant = mesmo_trajeto["fc_media"].mean()

                e_c1, e_c2, e_c3, e_c4 = st.columns(4)
                e_c1.metric(
                    "Vel. vs Média Trajeto",
                    fmt_val(treino["vel_media_kmh"], " km/h", 1),
                    fmt_delta(treino["vel_media_kmh"], media_vel_ant, " km/h", 1),
                )
                e_c1.caption(f"Média anterior ({len(mesmo_trajeto)}x): {fmt_val(media_vel_ant, ' km/h', 1)}")

                e_c2.metric(
                    "Potência vs Média Trajeto",
                    fmt_val(treino["potencia_media_w"], " W", 0),
                    fmt_delta(treino["potencia_media_w"], media_pot_ant, " W", 0),
                )
                e_c2.caption(f"Média anterior: {fmt_val(media_pot_ant, ' W', 0)}")

                e_c3.metric(
                    "Eficiência vs Média Trajeto",
                    fmt_val(treino["eficiencia_w_bpm"], "", 2),
                    fmt_delta(treino["eficiencia_w_bpm"], media_ef_ant, "", 2),
                )
                e_c3.caption(f"Média anterior: {fmt_val(media_ef_ant, '', 2)} W/bpm")

                e_c4.metric(
                    "FC vs Média Trajeto",
                    fmt_val(treino["fc_media"], " bpm", 0),
                    fmt_delta(treino["fc_media"], media_fc_ant, " bpm", 0),
                )
                e_c4.caption(
                    f"Última vez: {ultima_passagem['data_hora_sp'].strftime('%d/%m/%y')} "
                    f"({fmt_val(ultima_passagem['vel_media_kmh'], ' km/h', 1)})"
                )

                bullets_html = "<br>".join([f"• {item}" for item in detalhes_evo])
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div class="info-card-title">Diagnóstico: {veredito}</div>
                        <div class="info-card-sub">{bullets_html}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.subheader(f"Passagens anteriores no mesmo trajeto ({len(mesmo_trajeto)} encontradas)")
                hist_traj = mesmo_trajeto[
                    [
                        "data_hora_sp",
                        "nome_limpo",
                        "distancia_km",
                        "duracao_min",
                        "vel_media_kmh",
                        "elevacao_m",
                        "potencia_media_w",
                        "fc_media",
                        "eficiencia_w_bpm",
                        "cadencia_media_rpm",
                    ]
                ].copy()
                hist_traj["Data"] = hist_traj["data_hora_sp"].dt.strftime("%d/%m/%Y %H:%M")
                hist_traj = hist_traj.drop(columns=["data_hora_sp"]).rename(
                    columns={
                        "nome_limpo": "Atividade",
                        "distancia_km": "Dist. (km)",
                        "duracao_min": "Tempo (min)",
                        "vel_media_kmh": "Vel. (km/h)",
                        "elevacao_m": "Elev. (m)",
                        "potencia_media_w": "Pot. (W)",
                        "fc_media": "FC (bpm)",
                        "eficiencia_w_bpm": "W/bpm",
                        "cadencia_media_rpm": "Cad. (rpm)",
                    }
                )
                hist_traj = hist_traj[
                    [
                        "Data",
                        "Atividade",
                        "Dist. (km)",
                        "Tempo (min)",
                        "Vel. (km/h)",
                        "Elev. (m)",
                        "Pot. (W)",
                        "FC (bpm)",
                        "W/bpm",
                        "Cad. (rpm)",
                    ]
                ]
                hist_traj["Dist. (km)"] = hist_traj["Dist. (km)"].round(2)
                hist_traj["Tempo (min)"] = hist_traj["Tempo (min)"].round(0)
                hist_traj["Elev. (m)"] = hist_traj["Elev. (m)"].round(0)
                st.dataframe(hist_traj, use_container_width=True, hide_index=True, height=250)


# ==============================================================================
# ABA 5: SAÚDE & RECUPERAÇÃO (GARMIN FORERUNNER 965)
# ==============================================================================
with tab_saude:
    if df_garmin_saude.empty:
        st.info("Nenhum dado encontrado na tabela `garmin_saude_diaria`.")
    else:
        if dias is not None:
            data_ini_g = hoje_sp - pd.Timedelta(days=dias)
            df_g_filt = df_garmin_saude[df_garmin_saude["data"] >= data_ini_g].copy()
        else:
            df_g_filt = df_garmin_saude.copy()

        valid_g = df_g_filt[
            df_g_filt["sono_total_min"].notna() | df_g_filt["training_readiness_score"].notna()
        ]
        ref_g = valid_g.iloc[0] if not valid_g.empty else df_g_filt.iloc[0]

        st.subheader(f"Leitura mais recente ({ref_g['data']})")
        s1, s2, s3, s4, s5, s6 = st.columns(6)

        tr_val = ref_g.get("training_readiness_score")
        tr_lvl = ref_g.get("training_readiness_nivel")
        s1.metric(
            "Prontidão (Readiness)",
            fmt_val(tr_val, "", 0),
            str(tr_lvl) if pd.notna(tr_lvl) else None,
        )

        sono_min_val = ref_g.get("sono_total_min")
        sono_score_val = ref_g.get("sono_score")
        s2.metric(
            "Sono Última Noite",
            fmt_val(sono_min_val, " min", 0),
            f"Score: {fmt_val(sono_score_val, '', 0)}" if pd.notna(sono_score_val) else None,
        )
        if pd.notna(ref_g.get("sono_profundo_min")) or pd.notna(ref_g.get("sono_rem_min")):
            s2.caption(
                f"Profundo: {fmt_val(ref_g.get('sono_profundo_min'), 'm', 0)} · "
                f"REM: {fmt_val(ref_g.get('sono_rem_min'), 'm', 0)}"
            )

        hrv_val = ref_g.get("hrv_ultima_noite_ms")
        hrv_st = ref_g.get("hrv_status")
        s3.metric(
            "HRV Última Noite",
            fmt_val(hrv_val, " ms", 0),
            str(hrv_st) if pd.notna(hrv_st) else None,
        )

        bb_max = ref_g.get("body_battery_max")
        bb_min = ref_g.get("body_battery_min")
        s4.metric(
            "Body Battery",
            f"{fmt_val(bb_max, '', 0)} / {fmt_val(bb_min, '', 0)}" if (pd.notna(bb_max) or pd.notna(bb_min)) else "—",
            f"Estresse: {fmt_val(ref_g.get('estresse_medio'), '', 0)}" if pd.notna(ref_g.get("estresse_medio")) else None,
        )

        s5.metric("FC Repouso", fmt_val(ref_g.get("fc_repouso_bpm"), " bpm", 0))
        s6.metric("Passos", fmt_val(ref_g.get("passos"), "", 0), f"{ref_g.get('distancia_dia_km', 0):.1f} km")

        st.subheader("Médias do período selecionado")
        m_g1, m_g2, m_g3, m_g4, m_g5 = st.columns(5)
        m_g1.metric("Sono Médio", fmt_val(df_g_filt["sono_total_min"].mean(), " min", 0))
        m_g2.metric("HRV Médio", fmt_val(df_g_filt["hrv_ultima_noite_ms"].mean(), " ms", 1))
        m_g3.metric("Readiness Médio", fmt_val(df_g_filt["training_readiness_score"].mean(), "", 0))
        m_g4.metric("FC Repouso Méd.", fmt_val(df_g_filt["fc_repouso_bpm"].mean(), " bpm", 1))

        vo2_valid = df_g_filt["vo2max_ciclismo"].dropna()
        peso_valid = df_g_filt["peso_kg"].dropna()
        extra_txt = f"Peso: {peso_valid.iloc[0]:.1f} kg" if not peso_valid.empty else "Sem peso registrado"
        m_g5.metric(
            "VO2 Máx Bike",
            f"{vo2_valid.iloc[0]:.1f}" if not vo2_valid.empty else "—",
            extra_txt,
        )

        st.subheader("Histórico diário de saúde e recuperação")
        cols_saude_tab = [
            "data",
            "training_readiness_score",
            "training_readiness_nivel",
            "sono_total_min",
            "sono_profundo_min",
            "sono_rem_min",
            "sono_score",
            "hrv_ultima_noite_ms",
            "hrv_status",
            "body_battery_max",
            "body_battery_min",
            "estresse_medio",
            "fc_repouso_bpm",
            "passos",
            "vo2max_ciclismo",
        ]
        tab_s = df_g_filt[cols_saude_tab].copy().rename(
            columns={
                "data": "Data",
                "training_readiness_score": "Readiness",
                "training_readiness_nivel": "Nível",
                "sono_total_min": "Sono (min)",
                "sono_profundo_min": "Profundo (m)",
                "sono_rem_min": "REM (m)",
                "sono_score": "Score Sono",
                "hrv_ultima_noite_ms": "HRV (ms)",
                "hrv_status": "Status HRV",
                "body_battery_max": "BB Máx",
                "body_battery_min": "BB Mín",
                "estresse_medio": "Estresse",
                "fc_repouso_bpm": "FC Rep.",
                "passos": "Passos",
                "vo2max_ciclismo": "VO2 Bike",
            }
        )
        st.dataframe(tab_s, use_container_width=True, hide_index=True, height=300)

        if not df_garmin_ativ.empty:
            st.subheader("Métricas avançadas das atividades no Garmin")
            tab_ga = df_garmin_ativ[
                [
                    "data_hora_sp",
                    "modalidade",
                    "nome_atividade",
                    "distancia_km",
                    "potencia_media_w",
                    "fc_media",
                    "training_load_garmin",
                    "aerobic_training_effect",
                    "anaerobic_training_effect",
                    "tempo_recuperacao_horas",
                ]
            ].copy()
            tab_ga["data_hora_sp"] = tab_ga["data_hora_sp"].dt.strftime("%d/%m/%Y %H:%M")
            tab_ga = tab_ga.rename(
                columns={
                    "data_hora_sp": "Data",
                    "modalidade": "Modalidade",
                    "nome_atividade": "Atividade",
                    "distancia_km": "Dist. (km)",
                    "potencia_media_w": "Pot. (W)",
                    "fc_media": "FC (bpm)",
                    "training_load_garmin": "Load Garmin",
                    "aerobic_training_effect": "TE Aeróbico",
                    "anaerobic_training_effect": "TE Anaeróbico",
                    "tempo_recuperacao_horas": "Recup. (h)",
                }
            )
            st.dataframe(tab_ga.head(20), use_container_width=True, hide_index=True, height=240)


# ==============================================================================
# ABA 6: COMPOSIÇÃO CORPORAL (RELAXMEDIC / BIOIMPEDÂNCIA)
# ==============================================================================
with tab_bio:
    if df_comp.empty:
        st.info("Nenhuma medição encontrada na tabela `composicao_corporal`. Envie um print do Relaxmedic no chat para registrar.")
    else:
        ult_c = df_comp.iloc[0]
        ant_c = df_comp.iloc[1] if len(df_comp) > 1 else pd.Series(dtype=float)

        st.subheader(f"Última medição ({ult_c['data_hora_sp'].strftime('%d/%m/%Y %H:%M')} · {ult_c.get('origem', 'relaxmedic')})")

        b1, b2, b3, b4, b5, b6 = st.columns(6)
        peso_c = ult_c.get("peso_kg")
        alvo_c = ult_c.get("peso_alvo_kg")
        delta_alvo = (
            f"Alvo: {alvo_c:.1f} kg ({peso_c - alvo_c:+.1f} kg)"
            if pd.notna(peso_c) and pd.notna(alvo_c)
            else fmt_delta(peso_c, ant_c.get("peso_kg"), " kg", 2)
        )
        b1.metric("Peso", fmt_val(peso_c, " kg", 2), delta_alvo)

        b2.metric(
            "% Gordura",
            fmt_val(ult_c.get("gordura_corporal_pct"), "%", 1),
            f"{fmt_val(ult_c.get('gordura_corporal_kg'), ' kg', 1)} · {fmt_delta(ult_c.get('gordura_corporal_pct'), ant_c.get('gordura_corporal_pct'), '%', 1) or ''}".strip(" ·"),
        )

        b3.metric(
            "Músculo Esquelético",
            fmt_val(ult_c.get("musculo_esqueletico_kg"), " kg", 1),
            f"Total: {fmt_val(ult_c.get('massa_muscular_kg'), ' kg', 1)}",
        )

        b4.metric(
            "Água Corporal",
            fmt_val(ult_c.get("agua_corporal_pct"), "%", 1),
            fmt_val(ult_c.get("agua_corporal_kg"), " kg", 1),
        )

        b5.metric(
            "Gordura Visceral",
            fmt_val(ult_c.get("grau_gordura_visceral"), "", 0),
            f"IMC: {fmt_val(ult_c.get('imc'), '', 1)}",
        )

        b6.metric(
            "Score / TMB",
            f"{fmt_val(ult_c.get('pontuacao_corporal'), '', 0)}/100",
            f"TMB: {fmt_val(ult_c.get('taxa_metabolica_basal_kcal'), ' kcal', 0)}",
        )

        st.caption(
            f"Massa livre de gordura: {fmt_val(ult_c.get('peso_livre_gordura_kg'), ' kg', 1)} · "
            f"Gordura subcutânea: {fmt_val(ult_c.get('gordura_subcutanea_pct'), '%', 1)} · "
            f"SMI: {fmt_val(ult_c.get('smi'), ' kg/m²', 1)} · "
            f"Idade corporal: {fmt_val(ult_c.get('idade_corporal'), ' anos', 0)} · "
            f"WHR: {fmt_val(ult_c.get('whr'), '', 2)}"
        )

        st.subheader("Histórico de composição corporal")
        cols_bio_tab = [
            "data_hora_sp",
            "origem",
            "pontuacao_corporal",
            "peso_kg",
            "peso_alvo_kg",
            "gordura_corporal_kg",
            "gordura_corporal_pct",
            "musculo_esqueletico_kg",
            "massa_muscular_kg",
            "agua_corporal_pct",
            "imc",
            "grau_gordura_visceral",
            "taxa_metabolica_basal_kcal",
            "idade_corporal",
        ]
        tab_b = df_comp[cols_bio_tab].copy()
        tab_b["data_hora_sp"] = tab_b["data_hora_sp"].dt.strftime("%d/%m/%Y %H:%M")
        tab_b = tab_b.rename(
            columns={
                "data_hora_sp": "Data/Hora",
                "origem": "Origem",
                "pontuacao_corporal": "Score",
                "peso_kg": "Peso (kg)",
                "peso_alvo_kg": "Alvo (kg)",
                "gordura_corporal_kg": "Gord. (kg)",
                "gordura_corporal_pct": "Gord. (%)",
                "musculo_esqueletico_kg": "Músc. Esq. (kg)",
                "massa_muscular_kg": "Músc. Total (kg)",
                "agua_corporal_pct": "Água (%)",
                "imc": "IMC",
                "grau_gordura_visceral": "Visceral",
                "taxa_metabolica_basal_kcal": "TMB (kcal)",
                "idade_corporal": "Idade Corp.",
            }
        )
        st.dataframe(tab_b, use_container_width=True, hide_index=True, height=260)


# ==============================================================================
# ABA 7: CONSULTA & HISTÓRICO
# ==============================================================================
with tab_query:
    if df_filt.empty:
        st.info("Nenhuma sessão encontrada no filtro atual.")
    else:
        q1, q2, q3 = st.columns([2, 2, 2])
        max_km_val = float(df_filt["distancia_km"].max()) if not df_filt.empty else 100.0
        max_km_lim = max(10.0, float(np.ceil(max_km_val)))

        with q1:
            min_km = st.number_input("Distância mínima (km)", min_value=0.0, max_value=max_km_lim, value=0.0, step=5.0)
        with q2:
            somente_potencia = st.checkbox("Apenas sessões com potência (W)", value=False)
        with q3:
            ordenar_por = st.selectbox(
                "Ordenar por",
                options=["Data (mais recente)", "Distância (maior)", "Elevação (maior)", "Potência Média (maior)"],
                index=0,
            )

        df_q = df_filt[df_filt["distancia_km"] >= min_km].copy()
        if somente_potencia:
            df_q = df_q[df_q["potencia_media_w"].notna()]

        sort_map = {
            "Data (mais recente)": ("data_hora_sp", False),
            "Distância (maior)": ("distancia_km", False),
            "Elevação (maior)": ("elevacao_m", False),
            "Potência Média (maior)": ("potencia_media_w", False),
        }
        col_sort, asc = sort_map[ordenar_por]
        df_q = df_q.sort_values(col_sort, ascending=asc, na_position="last")

        st.caption(f"{len(df_q)} sessões encontradas")

        cols_q = [
            "data_hora_sp",
            "modalidade",
            "nome_atividade",
            "distancia_km",
            "duracao_h",
            "vel_media_kmh",
            "elevacao_m",
            "potencia_media_w",
            "potencia_np_w",
            "fc_media",
            "fc_max",
            "cadencia_media_rpm",
            "eficiencia_w_bpm",
            "carga_efetiva",
        ]
        tabela_q = df_q[cols_q].copy()
        tabela_q["data_hora_sp"] = tabela_q["data_hora_sp"].dt.strftime("%Y-%m-%d %H:%M")
        tabela_q["distancia_km"] = tabela_q["distancia_km"].round(2)
        tabela_q["duracao_h"] = tabela_q["duracao_h"].round(2)
        tabela_q["elevacao_m"] = tabela_q["elevacao_m"].round(0)

        st.dataframe(tabela_q, use_container_width=True, hide_index=True, height=380)

        csv_bytes = tabela_q.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Baixar consulta em CSV",
            data=csv_bytes,
            file_name="treinos_consulta.csv",
            mime="text/csv",
        )
