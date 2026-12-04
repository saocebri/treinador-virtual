import os
import numpy as np
import pandas as pd
import psycopg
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
            opacity: 0.8;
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


def get_database_url() -> str:
    url = ""
    try:
        if "DATABASE_URL" in st.secrets:
            url = str(st.secrets["DATABASE_URL"])
    except Exception:
        url = ""
    if not url:
        url = os.getenv("DATABASE_URL", "")
    url = url.strip().strip('"').strip("'")
    if not url:
        st.error("DATABASE_URL não configurada nos Secrets do Streamlit ou variáveis de ambiente.")
        st.stop()
    return url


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
    return df.sort_values("data_hora_sp", ascending=False).reset_index(drop=True)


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


# Cabeçalho enxuto
col_h1, col_h2 = st.columns([5, 1])
with col_h1:
    st.title("🚴 Treinador Virtual")
    st.caption("Painel em cards · Neon PostgreSQL + Strava")
with col_h2:
    st.write("")
    if st.button("↻ Atualizar", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

db_url = get_database_url()
df = load_sessions(db_url)

if df.empty:
    st.warning("Nenhuma sessão encontrada na tabela `treinos_sessoes`.")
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

modalidades_all = sorted(df["modalidade"].dropna().unique().tolist())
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
if modalidades_sel:
    df_base_mod = df_base_mod[df_base_mod["modalidade"].isin(modalidades_sel)]

if dias is not None:
    data_ini = hoje_sp - pd.Timedelta(days=dias)
    data_prev_ini = data_ini - pd.Timedelta(days=dias)
    df_filt = df_base_mod[df_base_mod["data"] >= data_ini].copy()
    df_prev = df_base_mod[
        (df_base_mod["data"] >= data_prev_ini) & (df_base_mod["data"] < data_ini)
    ].copy()
else:
    df_filt = df_base_mod.copy()
    df_prev = pd.DataFrame(columns=df_base_mod.columns)

if busca_nome.strip():
    termo = busca_nome.strip().lower()
    df_filt = df_filt[
        df_filt["nome_atividade"].fillna("").str.lower().str.contains(termo, regex=False)
    ]

tab_dash, tab_evol, tab_perf, tab_query = st.tabs(
    [
        "📊 Dashboard",
        "📈 Evolução & Carga",
        "⚡ Potência, FC & Eficiência",
        "🔎 Consulta & Histórico",
    ]
)

# ==============================================================================
# ABA 1: DASHBOARD (Cards principais + Cards por modalidade + Últimas sessões)
# ==============================================================================
with tab_dash:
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
    if not df_filt.empty:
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
        for idx, row in mod_res.iterrows():
            col_target = cols_mod[idx % len(cols_mod)]
            with col_target:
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
    else:
        st.info("Nenhuma sessão encontrada no filtro atual.")

    st.subheader("Últimas sessões")
    if not df_filt.empty:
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
# ABA 2: EVOLUÇÃO & CARGA (Cards de evolução + Carga CTL/ATL/TSB + Semanas)
# ==============================================================================
with tab_evol:
    st.subheader("Evolução vs. período anterior")
    ev1, ev2, ev3, ev4 = st.columns(4)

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
    if not df_filt.empty:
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
        for idx, row in sem_res.iterrows():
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
# ABA 3: POTÊNCIA, FC & EFICIÊNCIA (Cards gerais + Cadência Méd/Mín/Máx + Modalidades)
# ==============================================================================
with tab_perf:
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
        for idx, r in resumo_mod.iterrows():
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
    else:
        st.info("Sem dados de performance no filtro atual.")


# ==============================================================================
# ABA 4: CONSULTA & HISTÓRICO
# ==============================================================================
with tab_query:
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
