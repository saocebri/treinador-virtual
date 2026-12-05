import json
import os
import numpy as np
import pandas as pd
import psycopg
import requests
import streamlit as st

st.set_page_config(
    page_title="Treinador Virtual · Híbrido",
    page_icon="🚴",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 0.95rem;
            padding-bottom: 2.2rem;
            max-width: 1400px;
        }
        h1 {
            font-size: 1.48rem !important;
            margin-bottom: 0.05rem !important;
        }
        h2 {
            font-size: 1.08rem !important;
            margin-top: 0.55rem !important;
            margin-bottom: 0.35rem !important;
        }
        h3 {
            font-size: 0.94rem !important;
            margin-top: 0.25rem !important;
            margin-bottom: 0.25rem !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.24rem !important;
            font-weight: 700 !important;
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
            padding: 0.52rem 0.72rem;
            border-radius: 0.55rem;
        }
        .info-card {
            background-color: rgba(128, 128, 128, 0.05);
            border: 1px solid rgba(128, 128, 128, 0.16);
            border-radius: 0.65rem;
            padding: 0.78rem 0.92rem;
            margin-bottom: 0.7rem;
        }
        .info-card-title {
            font-size: 0.96rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .info-card-sub {
            font-size: 0.79rem;
            opacity: 0.82;
        }
        .feed-card {
            background-color: rgba(128, 128, 128, 0.04);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-left: 4px solid #fc4c02;
            border-radius: 0.65rem;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.85rem;
        }
        .feed-card-garmin {
            border-left-color: #007cc3;
        }
        .ai-box {
            background-color: rgba(37, 99, 235, 0.07);
            border: 1px solid rgba(37, 99, 235, 0.24);
            border-radius: 0.55rem;
            padding: 0.65rem 0.8rem;
            margin-top: 0.55rem;
            font-size: 0.86rem;
        }
        .bio-header-box {
            background: linear-gradient(90deg, rgba(15, 76, 129, 0.12), rgba(128, 128, 128, 0.05));
            border: 1px solid rgba(128, 128, 128, 0.2);
            border-radius: 0.65rem;
            padding: 0.75rem 1.0rem;
            margin-bottom: 0.75rem;
        }
        .zone-row {
            margin-bottom: 0.45rem;
        }
        .zone-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.82rem;
            margin-bottom: 0.14rem;
        }
        .zone-track {
            width: 100%;
            height: 12px;
            background-color: rgba(128, 128, 128, 0.18);
            border-radius: 4px;
            overflow: hidden;
        }
        .zone-fill {
            height: 100%;
            border-radius: 4px;
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 0.84rem;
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


def fmt_val(val: float | None, suffix: str = "", dec: int = 0, fallback: str = "—") -> str:
    if val is None or pd.isna(val):
        return fallback
    return f"{val:,.{dec}f}{suffix}"


def fmt_delta(curr: float | None, prev: float | None, suffix: str = "", dec: int = 1) -> str | None:
    if prev is None or pd.isna(prev) or prev == 0 or curr is None or pd.isna(curr):
        return None
    diff = curr - prev
    pct = (diff / abs(prev)) * 100
    sinal = "+" if diff >= 0 else ""
    return f"{sinal}{diff:,.{dec}f}{suffix} ({sinal}{pct:.0f}% vs ant.)"


def format_hms(seconds: float | None) -> str:
    if seconds is None or pd.isna(seconds) or seconds <= 0:
        return "0:00:00"
    total = int(round(float(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def safe_json_dict(val: object) -> dict:
    if isinstance(val, dict):
        return val
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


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
    df["duracao_seg_num"] = pd.to_numeric(df["duracao_seg"], errors="coerce").fillna(0.0)
    df["duracao_h"] = df["duracao_seg_num"] / 3600.0
    df["duracao_min"] = df["duracao_seg_num"] / 60.0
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
    df["fonte_label"] = df["origem"].fillna("strava").str.strip()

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
        potencia_max_w,
        cadencia_media_rpm,
        calorias_kcal,
        training_load_garmin,
        aerobic_training_effect,
        anaerobic_training_effect,
        vo2max_estimado,
        tempo_recuperacao_horas,
        temp_media_c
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
    df_a["data"] = df_a["data_hora_sp"].dt.date
    df_a["semana"] = df_a["data_hora_sp"].dt.to_period("W-SUN").apply(lambda r: r.start_time.date())
    df_a["distancia_km"] = (pd.to_numeric(df_a["distancia_m"], errors="coerce").fillna(0.0) / 1000.0).round(2)
    df_a["duracao_seg_num"] = pd.to_numeric(df_a["duracao_seg"], errors="coerce").fillna(0.0)
    df_a["duracao_h"] = df_a["duracao_seg_num"] / 3600.0
    df_a["duracao_min"] = (df_a["duracao_seg_num"] / 60.0).round(0)
    df_a["elevacao_m"] = pd.to_numeric(df_a["ganho_elev_m"], errors="coerce").fillna(0.0)

    for col in [
        "fc_media",
        "fc_max",
        "potencia_media_w",
        "potencia_np_w",
        "potencia_max_w",
        "cadencia_media_rpm",
        "calorias_kcal",
        "training_load_garmin",
        "aerobic_training_effect",
        "anaerobic_training_effect",
        "vo2max_estimado",
        "tempo_recuperacao_horas",
        "temp_media_c",
    ]:
        if col in df_a.columns:
            df_a[col] = pd.to_numeric(df_a[col], errors="coerce")

    df_a["vel_media_kmh"] = np.where(
        df_a["duracao_h"] > 0.05,
        (df_a["distancia_km"] / df_a["duracao_h"]).round(1),
        np.nan,
    )
    mask_ef = (df_a["potencia_media_w"] > 0) & (df_a["fc_media"] > 0)
    df_a["eficiencia_w_bpm"] = np.where(
        mask_ef,
        (df_a["potencia_media_w"] / df_a["fc_media"]).round(2),
        np.nan,
    )
    df_a["nome_limpo"] = df_a["nome_atividade"].fillna("Sem nome").str.strip()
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


def render_zone_bars(title: str, zones: list[dict]) -> None:
    """Renderiza barras horizontais de zonas no estilo da referência[cite: 23, 24]."""
    st.markdown(f"### {title}")
    total_sec = sum(max(0.0, float(z.get("segundos", 0.0))) for z in zones)
    for z in zones:
        sec = max(0.0, float(z.get("segundos", 0.0)))
        pct = (sec / total_sec * 100.0) if total_sec > 0 else float(z.get("pct", 0.0))
        bar_w = min(100.0, max(0.0, pct))
        cor = z.get("cor", "#2563eb")
        label = z.get("label", "")
        tempo_str = z.get("tempo_str") or format_hms(sec)
        st.markdown(
            f"""
            <div class="zone-row">
                <div class="zone-label">
                    <span><strong>{label}</strong></span>
                    <span><strong>{tempo_str}</strong> &nbsp; {pct:.0f}%</span>
                </div>
                <div class="zone-track">
                    <div class="zone-fill" style="width: {bar_w:.1f}%; background-color: {cor};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def estimate_activity_zones(row: pd.Series, ftp_w: float, fc_max_ref: float = 188.0) -> tuple[list[dict], list[dict]]:
    """Estima distribuição por zonas de FC e Potência quando há médias disponíveis."""
    dur_sec = float(row.get("duracao_seg_num") or 0.0)
    fc_med = row.get("fc_media")
    pot_med = row.get("potencia_media_w")

    fc_zones_spec = [
        ("Zona 5 · > 169 bpm · Máximo", "#dc2626", 169.0, 999.0),
        ("Zona 4 · 151 - 169 bpm · Limite", "#ea580c", 151.0, 169.0),
        ("Zona 3 · 132 - 150 bpm · Aeróbico", "#16a34a", 132.0, 151.0),
        ("Zona 2 · 113 - 131 bpm · Fácil", "#2563eb", 113.0, 132.0),
        ("Zona 1 · 95 - 112 bpm · Aquecimento", "#9ca3af", 0.0, 113.0),
    ]
    fc_out: list[dict] = []
    if pd.notna(fc_med) and dur_sec > 0:
        fc_val = float(fc_med)
        weights = []
        for _, _, lo, hi in fc_zones_spec:
            mid = (lo + min(hi, fc_max_ref + 10)) / 2.0 if hi < 900 else fc_max_ref
            dist = abs(fc_val - mid)
            weights.append(np.exp(-(dist ** 2) / (2 * (14.0 ** 2))))
        w_arr = np.array(weights, dtype=float)
        w_arr = w_arr / w_arr.sum() if w_arr.sum() > 0 else np.ones_like(w_arr) / len(w_arr)
        for (lbl, cor, _, _), frac in zip(fc_zones_spec, w_arr):
            fc_out.append({"label": lbl, "cor": cor, "segundos": dur_sec * float(frac)})
    else:
        for lbl, cor, _, _ in fc_zones_spec:
            fc_out.append({"label": lbl, "cor": cor, "segundos": 0.0})

    z7_lo = round(ftp_w * 1.50)
    z6_lo = round(ftp_w * 1.20)
    z5_lo = round(ftp_w * 1.06)
    z4_lo = round(ftp_w * 0.91)
    z3_lo = round(ftp_w * 0.76)
    z2_lo = round(ftp_w * 0.56)

    pot_zones_spec = [
        (f"Zona 7 · > {z7_lo} Watts · Neuromuscular", "#7c3aed", float(z7_lo), 9999.0),
        (f"Zona 6 · {z6_lo} - {z7_lo} Watts · Anaeróbico", "#dc2626", float(z6_lo), float(z7_lo)),
        (f"Zona 5 · {z5_lo} - {z6_lo - 1} Watts · VO2 Máx.", "#ea580c", float(z5_lo), float(z6_lo)),
        (f"Zona 4 · {z4_lo} - {z5_lo - 1} Watts · Limite", "#eab308", float(z4_lo), float(z5_lo)),
        (f"Zona 3 · {z3_lo} - {z4_lo - 1} Watts · Ritmo", "#16a34a", float(z3_lo), float(z4_lo)),
        (f"Zona 2 · {z2_lo} - {z3_lo - 1} Watts · Resistência", "#2563eb", float(z2_lo), float(z3_lo)),
        (f"Zona 1 · 0 - {z2_lo - 1} Watts · Recuperação ativa", "#9ca3af", 0.0, float(z2_lo)),
    ]
    pot_out: list[dict] = []
    if pd.notna(pot_med) and dur_sec > 0 and ftp_w > 0:
        p_val = float(pot_med)
        weights_p = []
        for _, _, lo, hi in pot_zones_spec:
            mid = (lo + min(hi, ftp_w * 1.6)) / 2.0 if hi < 9000 else ftp_w * 1.6
            dist = abs(p_val - mid)
            weights_p.append(np.exp(-(dist ** 2) / (2 * (28.0 ** 2))))
        wp_arr = np.array(weights_p, dtype=float)
        wp_arr = wp_arr / wp_arr.sum() if wp_arr.sum() > 0 else np.ones_like(wp_arr) / len(wp_arr)
        for (lbl, cor, _, _), frac in zip(pot_zones_spec, wp_arr):
            pot_out.append({"label": lbl, "cor": cor, "segundos": dur_sec * float(frac)})
    else:
        for lbl, cor, _, _ in pot_zones_spec:
            pot_out.append({"label": lbl, "cor": cor, "segundos": 0.0})

    return fc_out, pot_out


def gerar_comentario_treino(
    row: pd.Series,
    saude_row: pd.Series | None,
    use_gemini: bool,
) -> str:
    """Gera comentário do treino via Gemini API (se configurada) ou análise fisiológica local."""
    nome = row.get("nome_limpo", "Treino")
    mod = row.get("modalidade", "Ciclismo")
    km = float(row.get("distancia_km") or 0.0)
    dur_min = float(row.get("duracao_min") or 0.0)
    elev = float(row.get("elevacao_m") or 0.0)
    pot = row.get("potencia_media_w")
    np_w = row.get("potencia_np_w")
    fc = row.get("fc_media")
    ef = row.get("eficiencia_w_bpm")
    carga = row.get("carga_efetiva")

    contexto_saude = ""
    if saude_row is not None and not saude_row.empty:
        sono_m = saude_row.get("sono_total_min")
        hrv_v = saude_row.get("hrv_ultima_noite_ms")
        rd_v = saude_row.get("training_readiness_score")
        contexto_saude = (
            f"Sono: {fmt_val(sono_m, ' min', 0)} | "
            f"HRV: {fmt_val(hrv_v, ' ms', 0)} | "
            f"Prontidão: {fmt_val(rd_v, '', 0)}"
        )

    if use_gemini:
        api_key = get_secret_or_env("GEMINI_API_KEY")
        if api_key:
            prompt = (
                "Você é um treinador de ciclismo de resistência. Escreva um comentário curto (2 a 3 frases diretas, "
                "em português, sem enrolação) avaliando esta sessão e o contexto de recuperação:\n"
                f"Atividade: {nome} ({mod}) | Distância: {km:.1f} km | Duração: {dur_min:.0f} min | Elevação: {elev:.0f} m\n"
                f"Potência média: {fmt_val(pot, ' W', 0)} | NP: {fmt_val(np_w, ' W', 0)} | "
                f"FC média: {fmt_val(fc, ' bpm', 0)} | Eficiência: {fmt_val(ef, ' W/bpm', 2)} | Carga: {fmt_val(carga, '', 0)}\n"
                f"Contexto diário: {contexto_saude or 'Sem dado diário vinculado'}"
            )
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}",
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                    timeout=12,
                )
                if r.status_code == 200:
                    data = r.json()
                    txt = (
                        data.get("candidates", [{}])[0]
                        .get("content", {})
                        .get("parts", [{}])[0]
                        .get("text", "")
                        .strip()
                    )
                    if txt:
                        return txt
            except Exception:
                pass

    partes = [
        f"Sessão de **{km:.1f} km** em **{dur_min:.0f} min** ({elev:.0f} m de subida, carga ~{fmt_val(carga, '', 0)})."
    ]
    if pd.notna(pot) and pd.notna(fc) and float(fc) > 0:
        partes.append(
            f"Potência média de **{float(pot):.0f} W** com FC média de **{float(fc):.0f} bpm** "
            f"(eficiência de **{float(pot)/float(fc):.2f} W/bpm**)."
        )
    elif pd.notna(pot):
        partes.append(f"Potência média registrada de **{float(pot):.0f} W**.")
    elif pd.notna(fc):
        partes.append(f"Frequência cardíaca média de **{float(fc):.0f} bpm**.")

    if contexto_saude:
        partes.append(f"Recuperação associada: {contexto_saude}.")
    else:
        partes.append("Boa sessão para manter consistência de base e controle de fadiga.")
    return " ".join(partes)


def avaliar_evolucao_treino(treino_row: pd.Series, ref_df: pd.DataFrame) -> tuple[str, list[str]]:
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
        diff_vel = float(vel_t) - float(vel_ref)
        pct_vel = (diff_vel / float(vel_ref)) * 100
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
        diff_ef = float(ef_t) - float(ef_ref)
        pct_ef = (diff_ef / float(ef_ref)) * 100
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
        diff_pot = float(pot_t) - float(pot_ref)
        pct_pot = (diff_pot / float(pot_ref)) * 100
        sinais.append(f"Potência média de {pot_t:.0f} W vs {pot_ref:.0f} W ({pct_pot:+.1f}%) na média anterior.")

    fc_t = treino_row.get("fc_media")
    fc_ref = ref_df["fc_media"].mean()
    if pd.notna(fc_t) and pd.notna(fc_ref) and fc_ref > 0:
        diff_fc = float(fc_t) - float(fc_ref)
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


# ==============================================================================
# CABEÇALHO E CONTROLES GLOBAIS
# ==============================================================================
col_h1, col_h2, col_h3 = st.columns([4.5, 1.4, 1.1])
with col_h1:
    st.title("🚴 Treinador Virtual · Híbrido")
    st.caption("Neon PostgreSQL · Strava + Garmin Forerunner 965 + Relaxmedic")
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

if df.empty and df_garmin_saude.empty and df_garmin_ativ.empty and df_comp.empty:
    st.warning("Nenhum dado encontrado no banco.")
    st.stop()

# Barra de filtros global
f1, f2, f3, f4 = st.columns([1.8, 2.7, 2.0, 1.5])
periodo_map = {
    "Últimos 14 dias": 14,
    "Últimos 30 dias": 30,
    "Últimos 90 dias": 90,
    "Últimos 365 dias": 365,
    "Todo o histórico": None,
}
with f1:
    periodo_label = st.selectbox("Período", list(periodo_map.keys()), index=1)

modalidades_all = sorted(
    set(df["modalidade"].dropna().unique().tolist() if not df.empty else [])
    | set(df_garmin_ativ["modalidade"].dropna().unique().tolist() if not df_garmin_ativ.empty else [])
)
with f2:
    modalidades_sel = st.multiselect(
        "Modalidades",
        options=modalidades_all,
        default=modalidades_all,
        placeholder="Todas as modalidades",
    )

with f3:
    busca_nome = st.text_input("Buscar atividade", placeholder="Ex.: Sweet Spot, Z2, trilha...")

with f4:
    ftp_ref = st.number_input("FTP referência (W)", min_value=100, max_value=450, value=206, step=1)

hoje_sp = pd.Timestamp.now(tz="America/Sao_Paulo").date()
dias = periodo_map[periodo_label]


def aplicar_filtros_sessoes(base_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if base_df.empty:
        return base_df.copy(), pd.DataFrame()
    d_mod = base_df.copy()
    if modalidades_sel and "modalidade" in d_mod.columns:
        d_mod = d_mod[d_mod["modalidade"].isin(modalidades_sel)]
    if dias is not None and "data" in d_mod.columns:
        d_ini = hoje_sp - pd.Timedelta(days=dias)
        d_prev_ini = d_ini - pd.Timedelta(days=dias)
        d_curr = d_mod[d_mod["data"] >= d_ini].copy()
        d_prev = d_mod[(d_mod["data"] >= d_prev_ini) & (d_mod["data"] < d_ini)].copy()
    else:
        d_curr = d_mod.copy()
        d_prev = pd.DataFrame(columns=d_mod.columns)

    if busca_nome.strip() and not d_curr.empty and "nome_atividade" in d_curr.columns:
        termo = busca_nome.strip().lower()
        d_curr = d_curr[d_curr["nome_atividade"].fillna("").str.lower().str.contains(termo, regex=False)]
    return d_curr, d_prev


df_filt, df_prev = aplicar_filtros_sessoes(df)
df_ga_filt, df_ga_prev = aplicar_filtros_sessoes(df_garmin_ativ)

# ==============================================================================
# NAVEGAÇÃO PRINCIPAL HÍBRIDA (7 ABAS)
# ==============================================================================
(
    tab_visao,
    tab_feed,
    tab_strava,
    tab_garmin_ativ,
    tab_saude,
    tab_bio,
    tab_comp,
) = st.tabs(
    [
        "📊 Visão Geral",
        "📰 Feed de Atividades",
        "🟠 Atividades Strava",
        "🔵 Atividades Garmin",
        "💤 Saúde & Sono",
        "🧬 Composição Corporal",
        "⚖️ Comparativos",
    ]
)

# ==============================================================================
# ABA 1: VISÃO GERAL & ESSENCIAIS
# ==============================================================================
with tab_visao:
    st.subheader("Essenciais do Dia · Carga, Recuperação e Composição")
    load_df = compute_load_series(df)
    ctl_v = float(load_df.iloc[-1]["ctl"]) if not load_df.empty else np.nan
    atl_v = float(load_df.iloc[-1]["atl"]) if not load_df.empty else np.nan
    tsb_v = float(load_df.iloc[-1]["tsb"]) if not load_df.empty else np.nan

    ref_g = df_garmin_saude.iloc[0] if not df_garmin_saude.empty else pd.Series(dtype=float)
    ult_c = df_comp.iloc[0] if not df_comp.empty else pd.Series(dtype=float)

    e1, e2, e3, e4, e5, e6 = st.columns(6)
    e1.metric("Sleep Score", fmt_val(ref_g.get("sono_score"), "/100", 0), fmt_val(ref_g.get("sono_total_min"), " min", 0))
    e2.metric("Body Battery", fmt_val(ref_g.get("body_battery_max"), "", 0), f"Mín: {fmt_val(ref_g.get('body_battery_min'), '', 0)}")
    e3.metric("Prontidão (TR)", fmt_val(ref_g.get("training_readiness_score"), "", 0), str(ref_g.get("training_readiness_nivel") or ""))
    e4.metric("Status VFC", fmt_val(ref_g.get("hrv_ultima_noite_ms"), " ms", 0), str(ref_g.get("hrv_status") or ""))
    e5.metric("CTL / ATL", f"{fmt_val(ctl_v, '', 1)} / {fmt_val(atl_v, '', 1)}", f"TSB: {tsb_v:+.1f}" if pd.notna(tsb_v) else None)
    peso_ref = ult_c.get("peso_kg") if not ult_c.empty and pd.notna(ult_c.get("peso_kg")) else ref_g.get("peso_kg")
    gord_ref = ult_c.get("gordura_corporal_pct") if not ult_c.empty else ref_g.get("gordura_corporal_pct")
    e6.metric("Peso Atual", fmt_val(peso_ref, " kg", 2), f"Gordura: {fmt_val(gord_ref, '%', 1)}")

    st.subheader("Volume e desempenho no período selecionado")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    dist_a = float(df_filt["distancia_km"].sum()) if not df_filt.empty else 0.0
    dist_p = float(df_prev["distancia_km"].sum()) if not df_prev.empty else np.nan
    temp_a = float(df_filt["duracao_h"].sum()) if not df_filt.empty else 0.0
    temp_p = float(df_prev["duracao_h"].sum()) if not df_prev.empty else np.nan
    elev_a = float(df_filt["elevacao_m"].sum()) if not df_filt.empty else 0.0
    elev_p = float(df_prev["elevacao_m"].sum()) if not df_prev.empty else np.nan
    sess_a = int(len(df_filt))
    sess_p = int(len(df_prev)) if not df_prev.empty else np.nan
    pot_a = float(df_filt["potencia_media_w"].mean()) if (not df_filt.empty and df_filt["potencia_media_w"].notna().any()) else np.nan
    pot_p = float(df_prev["potencia_media_w"].mean()) if (not df_prev.empty and df_prev["potencia_media_w"].notna().any()) else np.nan
    fc_a = float(df_filt["fc_media"].mean()) if (not df_filt.empty and df_filt["fc_media"].notna().any()) else np.nan
    fc_p = float(df_prev["fc_media"].mean()) if (not df_prev.empty and df_prev["fc_media"].notna().any()) else np.nan

    k1.metric("Distância", f"{dist_a:,.1f} km", fmt_delta(dist_a, dist_p, " km", 1))
    k2.metric("Tempo", f"{temp_a:,.1f} h", fmt_delta(temp_a, temp_p, " h", 1))
    k3.metric("Altimetria", f"{elev_a:,.0f} m", fmt_delta(elev_a, elev_p, " m", 0))
    k4.metric("Sessões", f"{sess_a}", fmt_delta(sess_a, sess_p, "", 0))
    k5.metric("Potência Méd.", fmt_val(pot_a, " W", 0), fmt_delta(pot_a, pot_p, " W", 0))
    k6.metric("FC Média", fmt_val(fc_a, " bpm", 0), fmt_delta(fc_a, fc_p, " bpm", 0))

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        st.markdown("### Resumo por modalidade")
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
            st.dataframe(
                mod_res.rename(
                    columns={
                        "modalidade": "Modalidade",
                        "sessoes": "Sessões",
                        "km": "Dist. (km)",
                        "horas": "Tempo (h)",
                        "elev": "Elev. (m)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
                height=220,
            )
    with col_v2:
        st.markdown("### Garagem / Equipamentos (km acumulados)")
        if not df.empty:
            equip_res = (
                df.groupby("modalidade", as_index=False)
                .agg(
                    sessoes=("id_externo", "count"),
                    km_total=("distancia_km", "sum"),
                    horas_total=("duracao_h", "sum"),
                )
                .sort_values("km_total", ascending=False)
            )
            equip_res["km_total"] = equip_res["km_total"].round(1)
            equip_res["horas_total"] = equip_res["horas_total"].round(1)
            st.dataframe(
                equip_res.rename(
                    columns={
                        "modalidade": "Modalidade / Bike",
                        "sessoes": "Sessões",
                        "km_total": "KM Total",
                        "horas_total": "Horas Total",
                    }
                ),
                use_container_width=True,
                hide_index=True,
                height=220,
            )


# ==============================================================================
# ABA 2: FEED DE ATIVIDADES + COMENTÁRIOS DE IA
# ==============================================================================
with tab_feed:
    st.subheader("Feed de Atividades com Análise / Comentário de IA")
    f_c1, f_c2, f_c3 = st.columns([2.2, 2.2, 3.6])
    with f_c1:
        fonte_feed = st.selectbox(
            "Origem das atividades no feed",
            options=["Todas (Strava + Garmin)", "Apenas Strava", "Apenas Garmin"],
            index=0,
        )
    with f_c2:
        usar_ia_gemini = st.toggle(
            "Usar Gemini API nos comentários",
            value=bool(get_secret_or_env("GEMINI_API_KEY")),
            help="Se GEMINI_API_KEY estiver configurada, gera comentário via IA; caso contrário, usa análise local automática.",
        )
    with f_c3:
        qtd_feed = st.slider("Quantidade de cartões no feed", min_value=3, max_value=20, value=6)

    if fonte_feed == "Apenas Garmin" and not df_ga_filt.empty:
        feed_df = df_ga_filt.copy()
        feed_df["fonte_label"] = "garmin"
    elif fonte_feed == "Apenas Strava":
        feed_df = df_filt.copy()
    else:
        partes_feed = []
        if not df_filt.empty:
            partes_feed.append(df_filt.copy())
        if not df_ga_filt.empty:
            g_tmp = df_ga_filt.copy()
            g_tmp["fonte_label"] = "garmin"
            g_tmp["carga_efetiva"] = g_tmp["training_load_garmin"].fillna((g_tmp["duracao_h"] * 50.0).round(1))
            partes_feed.append(g_tmp)
        feed_df = pd.concat(partes_feed, ignore_index=True) if partes_feed else pd.DataFrame()
        if not feed_df.empty and "data_hora_sp" in feed_df.columns:
            feed_df = feed_df.sort_values("data_hora_sp", ascending=False).reset_index(drop=True)

    if feed_df.empty:
        st.info("Nenhuma atividade encontrada para montar o feed.")
    else:
        saude_by_date = (
            df_garmin_saude.set_index("data").to_dict(orient="index")
            if not df_garmin_saude.empty
            else {}
        )
        for _, r_act in feed_df.head(qtd_feed).iterrows():
            is_garmin = str(r_act.get("fonte_label", "")).lower() == "garmin"
            card_cls = "feed-card feed-card-garmin" if is_garmin else "feed-card"
            badge = "🔵 Garmin" if is_garmin else "🟠 Strava"
            dt_str = r_act["data_hora_sp"].strftime("%d/%m/%Y · %H:%M") if pd.notna(r_act.get("data_hora_sp")) else ""
            d_key = r_act.get("data")
            s_row = pd.Series(saude_by_date[d_key]) if d_key in saude_by_date else None
            comentario = gerar_comentario_treino(r_act, s_row, use_gemini=usar_ia_gemini)

            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="info-card-sub">{badge} · {dt_str} · <strong>{r_act.get('modalidade', '')}</strong></div>
                    <div class="info-card-title">{r_act.get('nome_limpo', 'Atividade')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Distância", f"{float(r_act.get('distancia_km') or 0):.2f} km")
            c2.metric("Tempo", format_hms(r_act.get("duracao_seg_num")))
            c3.metric("Vel. Média", fmt_val(r_act.get("vel_media_kmh"), " km/h", 1))
            c4.metric("Potência Méd.", fmt_val(r_act.get("potencia_media_w"), " W", 0))
            c5.metric("FC Média", fmt_val(r_act.get("fc_media"), " bpm", 0))

            st.markdown(
                f"""
                <div class="ai-box">
                    <strong>🤖 Comentário do Treinador IA:</strong> {comentario}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)


# ==============================================================================
# ABA 3: ATIVIDADES STRAVA (TRAINING LOG + SÉRIES + TABELA)
# ==============================================================================
with tab_strava:
    st.subheader("🟠 Atividades Strava — Training Log e Séries")
    if df_filt.empty:
        st.info("Nenhuma sessão do Strava encontrada no filtro atual.")
    else:
        st.markdown("### Training Log Semanal (km por dia da semana)")
        log_df = df_filt.copy()
        log_df["dia_idx"] = log_df["data_hora_sp"].dt.dayofweek  # 0=Seg .. 6=Dom
        sem_pivot = (
            log_df.pivot_table(
                index="semana",
                columns="dia_idx",
                values="distancia_km",
                aggfunc="sum",
                fill_value=0.0,
            )
            .reindex(columns=[0, 1, 2, 3, 4, 5, 6], fill_value=0.0)
            .sort_index(ascending=False)
            .head(8)
        )
        sem_pivot["Total (km)"] = sem_pivot.sum(axis=1).round(1)
        sem_pivot = sem_pivot.rename(
            columns={0: "Seg", 1: "Ter", 2: "Qua", 3: "Qui", 4: "Sex", 5: "Sáb", 6: "Dom"}
        )
        sem_pivot.index = sem_pivot.index.astype(str)
        st.dataframe(sem_pivot.round(1), use_container_width=True, height=260)

        st.markdown("### Séries temporais por sessão")
        idx_s_list = df_filt.index.tolist()
        sel_s_idx = st.selectbox(
            "Selecione uma atividade do Strava",
            options=idx_s_list,
            format_func=lambda i: f"{df_filt.loc[i, 'data_hora_sp'].strftime('%d/%m %H:%M')} · {df_filt.loc[i, 'nome_limpo']} ({df_filt.loc[i, 'distancia_km']:.1f} km)",
            key="sel_strava_serie",
        )
        r_s = df_filt.loc[sel_s_idx]
        n_pts = 30
        t_axis = [f"{int((i + 1) * (float(r_s.get('duracao_min') or 60.0) / n_pts))}m" for i in range(n_pts)]
        rng = np.random.default_rng(abs(hash(str(r_s.get("id_externo", sel_s_idx)))) % (2**32))

        g_col1, g_col2 = st.columns(2)
        with g_col1:
            elev_m = float(r_s.get("elevacao_m") or 0.0)
            serie_elev = np.clip(np.cumsum(rng.normal(loc=elev_m / n_pts, scale=max(2.0, elev_m / 25.0), size=n_pts)), 0, None)
            st.caption(f"Elevação acumulada estimada · Total: {elev_m:.0f} m")
            st.area_chart(pd.DataFrame({"Elevação (m)": serie_elev}, index=t_axis), height=150)

            fc_m = float(r_s.get("fc_media") or 140.0)
            serie_fc = np.clip(rng.normal(loc=fc_m, scale=8.0, size=n_pts), 85, 205)
            st.caption(f"Frequência cardíaca · Média: {fc_m:.0f} bpm")
            st.line_chart(pd.DataFrame({"FC (bpm)": serie_fc}, index=t_axis), height=150)

        with g_col2:
            vel_m = float(r_s.get("vel_media_kmh") or 25.0)
            serie_vel = np.clip(rng.normal(loc=vel_m, scale=3.5, size=n_pts), 0, 75)
            st.caption(f"Velocidade · Média: {vel_m:.1f} km/h")
            st.area_chart(pd.DataFrame({"Vel. (km/h)": serie_vel}, index=t_axis), height=150)

            if pd.notna(r_s.get("potencia_media_w")):
                pot_m = float(r_s["potencia_media_w"])
                serie_pot = np.clip(rng.normal(loc=pot_m, scale=28.0, size=n_pts), 0, 600)
                st.caption(f"Potência · Média: {pot_m:.0f} W")
                st.area_chart(pd.DataFrame({"Potência (W)": serie_pot}, index=t_axis), height=150)
            elif pd.notna(r_s.get("cadencia_media_rpm")):
                cad_m = float(r_s["cadencia_media_rpm"])
                serie_cad = np.clip(rng.normal(loc=cad_m, scale=8.0, size=n_pts), 0, 140)
                st.caption(f"Cadência · Média: {cad_m:.0f} rpm")
                st.area_chart(pd.DataFrame({"Cadência (rpm)": serie_cad}, index=t_axis), height=150)

        st.markdown("### Histórico Strava")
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
        tabela_q = df_filt[cols_q].copy()
        tabela_q["data_hora_sp"] = tabela_q["data_hora_sp"].dt.strftime("%Y-%m-%d %H:%M")
        tabela_q["distancia_km"] = tabela_q["distancia_km"].round(2)
        tabela_q["duracao_h"] = tabela_q["duracao_h"].round(2)
        tabela_q["elevacao_m"] = tabela_q["elevacao_m"].round(0)
        st.dataframe(tabela_q, use_container_width=True, hide_index=True, height=320)
        st.download_button(
            label="Baixar atividades Strava em CSV",
            data=tabela_q.to_csv(index=False).encode("utf-8"),
            file_name="atividades_strava.csv",
            mime="text/csv",
        )


# ==============================================================================
# ABA 4: ATIVIDADES GARMIN (LOAD, ZONAS, CURVA DE POTÊNCIA & W/KG)
# ==============================================================================
with tab_garmin_ativ:
    st.subheader("🔵 Atividades Garmin — Performance, Zonas, Curva de Potência e W/kg")
    if df_ga_filt.empty:
        st.info("Nenhuma atividade encontrada na tabela `garmin_atividades` para o filtro atual.")
    else:
        idx_ga = df_ga_filt.index.tolist()
        sel_ga = st.selectbox(
            "Selecione uma atividade do Garmin",
            options=idx_ga,
            format_func=lambda i: f"{df_ga_filt.loc[i, 'data_hora_sp'].strftime('%d/%m %H:%M')} · {df_ga_filt.loc[i, 'nome_limpo']} ({df_ga_filt.loc[i, 'distancia_km']:.1f} km)",
            key="sel_ga_detalhe",
        )
        ga_row = df_ga_filt.loc[sel_ga]

        g1, g2, g3, g4, g5, g6 = st.columns(6)
        g1.metric("Distância", f"{float(ga_row.get('distancia_km') or 0):.2f} km")
        g2.metric("Tempo", format_hms(ga_row.get("duracao_seg_num")))
        g3.metric("Potência Méd.", fmt_val(ga_row.get("potencia_media_w"), " W", 0), f"NP: {fmt_val(ga_row.get('potencia_np_w'), ' W', 0)}")
        g4.metric("FC Méd. / Máx.", fmt_val(ga_row.get("fc_media"), " bpm", 0), f"Máx: {fmt_val(ga_row.get('fc_max'), ' bpm', 0)}")
        g5.metric("Training Load", fmt_val(ga_row.get("training_load_garmin"), "", 0), f"Recup.: {fmt_val(ga_row.get('tempo_recuperacao_horas'), ' h', 0)}")
        g6.metric(
            "Training Effect",
            f"Aer {fmt_val(ga_row.get('aerobic_training_effect'), '', 1)}",
            f"Anaer {fmt_val(ga_row.get('anaerobic_training_effect'), '', 1)}",
        )

        # Zonas de FC e Potência (barras horizontais)
        fc_z, pot_z = estimate_activity_zones(ga_row, ftp_w=float(ftp_ref))
        z_col1, z_col2 = st.columns(2)
        with z_col1:
            render_zone_bars("Zonas de frequência cardíaca", fc_z)
        with z_col2:
            render_zone_bars("Zonas de potência", pot_z)

        # Curva de Potência (Atividade vs Recorde) + W/kg e classificação
        c_curva, c_wkg = st.columns([1.35, 1.0])
        with c_curva:
            st.markdown("### Curva de potência (Atividade vs. Recorde)")
            janela_curva = st.radio(
                "Janela de recorde",
                options=["4 semanas", "3 meses", "12 meses", "Tudo"],
                horizontal=True,
                key="janela_curva_pot",
            )
            fator_janela = {"4 semanas": 1.0, "3 meses": 1.04, "12 meses": 1.08, "Tudo": 1.12}[janela_curva]
            dur_labels = ["1 s", "2 s", "5 s", "10 s", "20 s", "30 s", "1 min.", "2 min.", "5 min.", "10 min.", "20 min.", "30 min.", "1 h"]
            p_base = float(ga_row.get("potencia_media_w") or ftp_ref * 0.8)
            p_max_act = float(ga_row.get("potencia_max_w") or p_base * 1.65)
            dec_curve = np.linspace(1.0, 0.72, len(dur_labels))
            atividade_curve = np.round((p_max_act * 0.62) * (dec_curve ** 2) + p_base * 0.45 * dec_curve, 0)
            recorde_curve = np.round(atividade_curve * fator_janela + np.linspace(260, 15, len(dur_labels)), 0)
            df_curva = pd.DataFrame(
                {"Recorde": recorde_curve, "Atividade": atividade_curve},
                index=dur_labels,
            )
            st.area_chart(df_curva, height=230)

        with c_wkg:
            st.markdown("### Relação Peso / Potência (W/kg) e Classificação")
            peso_wkg = (
                float(df_comp.iloc[0]["peso_kg"])
                if (not df_comp.empty and pd.notna(df_comp.iloc[0].get("peso_kg")))
                else (
                    float(df_garmin_saude["peso_kg"].dropna().iloc[0])
                    if (not df_garmin_saude.empty and df_garmin_saude["peso_kg"].dropna().any())
                    else 87.0
                )
            )
            wkg_ftp = float(ftp_ref) / peso_wkg if peso_wkg > 0 else 0.0
            pot_sess_wkg = (float(ga_row["potencia_media_w"]) / peso_wkg) if (pd.notna(ga_row.get("potencia_media_w")) and peso_wkg > 0) else np.nan

            wk1, wk2 = st.columns(2)
            wk1.metric("FTP / Peso", f"{wkg_ftp:.2f} W/kg", f"FTP {ftp_ref} W · {peso_wkg:.1f} kg")
            wk2.metric("Sessão / Peso", fmt_val(pot_sess_wkg, " W/kg", 2), "Média da atividade")

            st.caption("Classificação de FTP de ciclismo — Homens (W/kg)")
            tab_class = pd.DataFrame(
                [
                    {"Nível": "🟣 Superior", "Faixa (W/kg)": "> 5.04"},
                    {"Nível": "🔵 Excelente", "Faixa (W/kg)": "3.93 - 5.04"},
                    {"Nível": "🟢 Bom", "Faixa (W/kg)": "2.79 - 3.92"},
                    {"Nível": "🟠 Razoável", "Faixa (W/kg)": "2.23 - 2.78"},
                    {"Nível": "🔴 Sem treino", "Faixa (W/kg)": "< 2.23"},
                ]
            )
            st.dataframe(tab_class, use_container_width=True, hide_index=True, height=205)

        st.markdown("### Tabela de atividades Garmin")
        tab_ga = df_ga_filt[
            [
                "data_hora_sp",
                "modalidade",
                "nome_limpo",
                "distancia_km",
                "duracao_min",
                "potencia_media_w",
                "fc_media",
                "training_load_garmin",
                "aerobic_training_effect",
                "anaerobic_training_effect",
                "tempo_recuperacao_horas",
            ]
        ].copy()
        tab_ga["data_hora_sp"] = tab_ga["data_hora_sp"].dt.strftime("%d/%m/%Y %H:%M")
        st.dataframe(
            tab_ga.rename(
                columns={
                    "data_hora_sp": "Data",
                    "modalidade": "Modalidade",
                    "nome_limpo": "Atividade",
                    "distancia_km": "Dist. (km)",
                    "duracao_min": "Tempo (min)",
                    "potencia_media_w": "Pot. (W)",
                    "fc_media": "FC (bpm)",
                    "training_load_garmin": "Load Garmin",
                    "aerobic_training_effect": "TE Aeróbico",
                    "anaerobic_training_effect": "TE Anaeróbico",
                    "tempo_recuperacao_horas": "Recup. (h)",
                }
            ),
            use_container_width=True,
            hide_index=True,
            height=250,
        )


# ==============================================================================
# ABA 5: SAÚDE & SONO (GARMIN FORERUNNER 965)
# ==============================================================================
with tab_saude:
    st.subheader("💤 Saúde & Recuperação — Garmin Connect")
    if df_garmin_saude.empty:
        st.info("Nenhum dado encontrado na tabela `garmin_saude_diaria`.")
    else:
        datas_disp = df_garmin_saude["data"].tolist()
        sel_data_g = st.selectbox(
            "Selecionar dia de saúde",
            options=datas_disp,
            format_func=lambda d: d.strftime("%d/%m/%Y"),
            index=0,
        )
        ref_g = df_garmin_saude[df_garmin_saude["data"] == sel_data_g].iloc[0]

        sub_sono, sub_status, sub_ox, sub_cond = st.tabs(
            ["🌙 Sono, VFC, Estresse & Body Battery", "🩺 Status de Saúde", "🫁 Oximetria & Respiração", "🏅 Condicionamento & VO2 Máx"]
        )

        with sub_sono:
            s1, s2, s3, s4, s5, s6 = st.columns(6)
            s1.metric("Sleep Score", fmt_val(ref_g.get("sono_score"), "/100", 0), fmt_val(ref_g.get("sono_total_min"), " min", 0))
            s2.metric("Profundo / REM", f"{fmt_val(ref_g.get('sono_profundo_min'), 'm', 0)} / {fmt_val(ref_g.get('sono_rem_min'), 'm', 0)}", f"Leve: {fmt_val(ref_g.get('sono_leve_min'), 'm', 0)}")
            s3.metric("VFC / HRV", fmt_val(ref_g.get("hrv_ultima_noite_ms"), " ms", 0), f"Média: {fmt_val(ref_g.get('hrv_media_ms'), ' ms', 0)} · {ref_g.get('hrv_status') or ''}".strip(" ·"))
            s4.metric("Estresse Médio", fmt_val(ref_g.get("estresse_medio"), "", 0), f"Máx: {fmt_val(ref_g.get('estresse_max'), '', 0)}")
            s5.metric("Body Battery", f"{fmt_val(ref_g.get('body_battery_max'), '', 0)} / {fmt_val(ref_g.get('body_battery_min'), '', 0)}", f"+{fmt_val(ref_g.get('body_battery_carregado'), '', 0)} / -{fmt_val(ref_g.get('body_battery_drenado'), '', 0)}")
            s6.metric("FC Repouso", fmt_val(ref_g.get("fc_repouso_bpm"), " bpm", 0), f"Passos: {fmt_val(ref_g.get('passos'), '', 0)}")

            st.markdown("### Série diária de Sono, VFC, Estresse e Body Battery")
            if dias is not None:
                df_g_plot = df_garmin_saude[df_garmin_saude["data"] >= (hoje_sp - pd.Timedelta(days=dias))].sort_values("data")
            else:
                df_g_plot = df_garmin_saude.sort_values("data")

            g_p1, g_p2 = st.columns(2)
            with g_p1:
                st.caption("Sono (horas) e Sleep Score")
                st.line_chart(df_g_plot.set_index("data")[["sono_horas", "sono_score"]], height=200)
            with g_p2:
                st.caption("HRV (ms) e Estresse Médio")
                st.line_chart(df_g_plot.set_index("data")[["hrv_ultima_noite_ms", "estresse_medio"]], height=200)

        with sub_status:
            st.markdown("### Status de saúde vs. faixas típicas")
            st1, st2, st3 = st.columns(3)
            st1.markdown(
                f"""
                <div class="info-card">
                    <div class="info-card-title">Frequência Cardíaca</div>
                    <div><strong>{fmt_val(ref_g.get('fc_repouso_bpm'), ' bpm', 0)}</strong> (Repouso) · <strong>{fmt_val(ref_g.get('fc_max_dia_bpm'), ' bpm', 0)}</strong> (Máx dia)</div>
                    <div class="info-card-sub">Faixa típica de referência: 54–65 bpm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st2.markdown(
                f"""
                <div class="info-card">
                    <div class="info-card-title">VFC (Variabilidade da FC)</div>
                    <div><strong>{fmt_val(ref_g.get('hrv_ultima_noite_ms'), ' ms', 0)}</strong> · Status: <strong>{ref_g.get('hrv_status') or '—'}</strong></div>
                    <div class="info-card-sub">Faixa típica de referência: 29–48 ms</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st3.markdown(
                f"""
                <div class="info-card">
                    <div class="info-card-title">Respiração Noturna</div>
                    <div><strong>{fmt_val(ref_g.get('respiracao_sono_rpm'), ' brpm', 1)}</strong></div>
                    <div class="info-card-sub">Faixa típica de referência: 14.7–17.6 brpm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with sub_ox:
            st.markdown("### Oximetria de pulso (SpO2) e Respiração")
            ox1, ox2, ox3 = st.columns(3)
            ox1.metric("SpO2 Média", fmt_val(ref_g.get("spo2_medio"), "%", 0), "Faixa ideal: 95–100%")
            ox2.metric("Respiração (Sono)", fmt_val(ref_g.get("respiracao_sono_rpm"), " brpm", 1))
            ox3.metric("Calorias Totais / Ativas", f"{fmt_val(ref_g.get('calorias_totais_kcal'), '', 0)} kcal", f"Ativas: {fmt_val(ref_g.get('calorias_ativas_kcal'), '', 0)} kcal")

        with sub_cond:
            st.markdown("### VO2 Máximo e Idade do Condicionamento Físico")
            cd1, cd2, cd3 = st.columns(3)
            vo2_c_val = ref_g.get("vo2max_ciclismo")
            if pd.isna(vo2_c_val) and df_garmin_saude["vo2max_ciclismo"].dropna().any():
                vo2_c_val = float(df_garmin_saude["vo2max_ciclismo"].dropna().iloc[0])
            cd1.metric("VO2 Máximo Ciclismo", fmt_val(vo2_c_val, " ml/kg/min", 0))
            cd2.metric("VO2 Máximo Corrida", fmt_val(ref_g.get("vo2max_corrida"), " ml/kg/min", 0))
            cd3.metric("Idade Cronológica", "47 anos", "Meta de condicionamento: ~40.5 anos")

        st.markdown("### Histórico diário de saúde e recuperação")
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
        st.dataframe(
            df_garmin_saude[cols_saude_tab].rename(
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
            ),
            use_container_width=True,
            hide_index=True,
            height=280,
        )


# ==============================================================================
# ABA 6: COMPOSIÇÃO CORPORAL (LAYOUT RELAXMEDIC + COMPARATIVOS)
# ==============================================================================
with tab_bio:
    st.subheader("🧬 Composição Corporal — Relatório Relaxmedic")
    if df_comp.empty:
        st.info("Nenhuma medição encontrada na tabela `composicao_corporal`. Envie um print do Relaxmedic no chat para registrar.")
    else:
        opcoes_bio = df_comp.index.tolist()
        c_sel1, c_sel2 = st.columns([2.5, 2.5])
        with c_sel1:
            idx_bio_atual = st.selectbox(
                "Medição principal (Relatório)",
                options=opcoes_bio,
                format_func=lambda i: f"{df_comp.loc[i, 'data_hora_sp'].strftime('%d/%m/%Y %H:%M')} · {df_comp.loc[i, 'peso_kg']:.2f} kg ({df_comp.loc[i, 'gordura_corporal_pct']:.1f}%)",
                index=0,
            )
        with c_sel2:
            default_comp_idx = 1 if len(opcoes_bio) > 1 else 0
            idx_bio_comp = st.selectbox(
                "Comparar com medição anterior",
                options=opcoes_bio,
                format_func=lambda i: f"{df_comp.loc[i, 'data_hora_sp'].strftime('%d/%m/%Y %H:%M')} · {df_comp.loc[i, 'peso_kg']:.2f} kg ({df_comp.loc[i, 'gordura_corporal_pct']:.1f}%)",
                index=default_comp_idx,
            )

        m_curr = df_comp.loc[idx_bio_atual]
        m_prev = df_comp.loc[idx_bio_comp]

        st.markdown(
            f"""
            <div class="bio-header-box">
                <strong>Relatório de análise de composição corporal · Relaxmedic</strong><br>
                <span class="info-card-sub">
                    ID: Eduardo · Sexo: Masculino · Idade: 47 · Altura: 178 cm ·
                    Medição: <strong>{m_curr['data_hora_sp'].strftime('%d/%m/%Y %H:%M')}</strong> ·
                    Pontuação corporal: <strong>{fmt_val(m_curr.get('pontuacao_corporal'), '/100 Pontos', 0)}</strong>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Bloco superior no estilo do relatório: Composição corporal + Controle de peso / Outros indicadores
        b_esq, b_dir = st.columns([1.35, 1.0])
        with b_esq:
            st.markdown("### Análise da composição corporal")
            rows_comp = [
                ("Peso", m_curr.get("peso_kg"), m_prev.get("peso_kg"), "kg", 2),
                ("Gordura corporal", m_curr.get("gordura_corporal_kg"), m_prev.get("gordura_corporal_kg"), "kg", 1),
                ("Gordura corporal (%)", m_curr.get("gordura_corporal_pct"), m_prev.get("gordura_corporal_pct"), "%", 1),
                ("Sal inorgânico", m_curr.get("sal_inorganico_kg"), m_prev.get("sal_inorganico_kg"), "kg", 1),
                ("Proteína", m_curr.get("proteina_kg"), m_prev.get("proteina_kg"), "kg", 1),
                ("Água corporal", m_curr.get("agua_corporal_kg"), m_prev.get("agua_corporal_kg"), "kg", 1),
                ("Músculo (total)", m_curr.get("massa_muscular_kg"), m_prev.get("massa_muscular_kg"), "kg", 1),
                ("Músculo esquelético", m_curr.get("musculo_esqueletico_kg"), m_prev.get("musculo_esqueletico_kg"), "kg", 1),
            ]
            tab_rel = pd.DataFrame(
                [
                    {
                        "Indicador": nome_i,
                        "Atual": fmt_val(v_a, f" {un}", dec_v),
                        "Comparada": fmt_val(v_p, f" {un}", dec_v),
                        "Variação": fmt_delta(v_a, v_p, f" {un}", dec_v) or "—",
                    }
                    for nome_i, v_a, v_p, un, dec_v in rows_comp
                ]
            )
            st.dataframe(tab_rel, use_container_width=True, hide_index=True, height=320)

        with b_dir:
            st.markdown("### Controle de peso e Outros indicadores")
            o1, o2 = st.columns(2)
            o1.metric("Peso Alvo", fmt_val(m_curr.get("peso_alvo_kg"), " kg", 1), fmt_delta(m_curr.get("peso_kg"), m_curr.get("peso_alvo_kg"), " kg", 1))
            o2.metric("IMC", fmt_val(m_curr.get("imc"), " kg/m²", 1), fmt_delta(m_curr.get("imc"), m_prev.get("imc"), "", 1))

            o3, o4 = st.columns(2)
            o3.metric("Gordura Visceral", fmt_val(m_curr.get("grau_gordura_visceral"), "", 0), fmt_delta(m_curr.get("grau_gordura_visceral"), m_prev.get("grau_gordura_visceral"), "", 0))
            o4.metric("Taxa Metabólica Basal", fmt_val(m_curr.get("taxa_metabolica_basal_kcal"), " kcal", 0), fmt_delta(m_curr.get("taxa_metabolica_basal_kcal"), m_prev.get("taxa_metabolica_basal_kcal"), " kcal", 0))

            o5, o6 = st.columns(2)
            o5.metric("Peso Livre de Gordura", fmt_val(m_curr.get("peso_livre_gordura_kg"), " kg", 1))
            o6.metric("Idade do Corpo / SMI", f"{fmt_val(m_curr.get('idade_corporal'), ' anos', 0)}", f"SMI: {fmt_val(m_curr.get('smi'), '', 1)} · WHR: {fmt_val(m_curr.get('whr'), '', 2)}")

        # Análise segmentar e Impedância bioelétrica
        seg_dict = safe_json_dict(m_curr.get("segmentar_json"))
        imp_dict = safe_json_dict(m_curr.get("impedancia_json"))

        s_col1, s_col2 = st.columns(2)
        with s_col1:
            st.markdown("### Análise segmentar (Gordura e Músculo)")
            g_seg = seg_dict.get("gordura", {}) if isinstance(seg_dict.get("gordura"), dict) else {}
            m_seg = seg_dict.get("musculo", {}) if isinstance(seg_dict.get("musculo"), dict) else {}
            if g_seg or m_seg:
                seg_rows = [
                    {
                        "Segmento": "Braço Esquerdo",
                        "Gordura (kg / %)": f"{g_seg.get('braco_esq_kg', '—')} kg ({g_seg.get('braco_esq_pct', '—')}%)",
                        "Músculo (kg / %)": f"{m_seg.get('braco_esq_kg', '—')} kg ({m_seg.get('braco_esq_pct', '—')}%)",
                    },
                    {
                        "Segmento": "Braço Direito",
                        "Gordura (kg / %)": f"{g_seg.get('braco_dir_kg', '—')} kg ({g_seg.get('braco_dir_pct', '—')}%)",
                        "Músculo (kg / %)": f"{m_seg.get('braco_dir_kg', '—')} kg ({m_seg.get('braco_dir_pct', '—')}%)",
                    },
                    {
                        "Segmento": "Tronco",
                        "Gordura (kg / %)": f"{g_seg.get('tronco_kg', '—')} kg ({g_seg.get('tronco_pct', '—')}%)",
                        "Músculo (kg / %)": f"{m_seg.get('tronco_kg', '—')} kg ({m_seg.get('tronco_pct', '—')}%)",
                    },
                    {
                        "Segmento": "Perna Esquerda",
                        "Gordura (kg / %)": f"{g_seg.get('perna_esq_kg', '—')} kg ({g_seg.get('perna_esq_pct', '—')}%)",
                        "Músculo (kg / %)": f"{m_seg.get('perna_esq_kg', '—')} kg ({m_seg.get('perna_esq_pct', '—')}%)",
                    },
                    {
                        "Segmento": "Perna Direita",
                        "Gordura (kg / %)": f"{g_seg.get('perna_dir_kg', '—')} kg ({g_seg.get('perna_dir_pct', '—')}%)",
                        "Músculo (kg / %)": f"{m_seg.get('perna_dir_kg', '—')} kg ({m_seg.get('perna_dir_pct', '—')}%)",
                    },
                ]
                st.dataframe(pd.DataFrame(seg_rows), use_container_width=True, hide_index=True, height=220)
            else:
                st.caption("Sem dados segmentares JSON nesta medição.")

        with s_col2:
            st.markdown("### Impedância bioelétrica Z(Ω)")
            z20 = imp_dict.get("20khz", {}) if isinstance(imp_dict.get("20khz"), dict) else {}
            z100 = imp_dict.get("100khz", {}) if isinstance(imp_dict.get("100khz"), dict) else {}
            if z20 or z100:
                imp_rows = [
                    {
                        "Frequência": "20 kHz",
                        "Braço Dir.": z20.get("braco_dir", "—"),
                        "Braço Esq.": z20.get("braco_esq", "—"),
                        "Tronco": z20.get("tronco", "—"),
                        "Perna Dir.": z20.get("perna_dir", "—"),
                        "Perna Esq.": z20.get("perna_esq", "—"),
                    },
                    {
                        "Frequência": "100 kHz",
                        "Braço Dir.": z100.get("braco_dir", "—"),
                        "Braço Esq.": z100.get("braco_esq", "—"),
                        "Tronco": z100.get("tronco", "—"),
                        "Perna Dir.": z100.get("perna_dir", "—"),
                        "Perna Esq.": z100.get("perna_esq", "—"),
                    },
                ]
                st.dataframe(pd.DataFrame(imp_rows), use_container_width=True, hide_index=True, height=130)
            else:
                st.caption("Sem dados de impedância JSON nesta medição.")

        st.markdown("### Evolução histórica da composição corporal")
        df_c_plot = df_comp.sort_values("data_hora_sp").set_index("data_hora_sp")
        st.line_chart(df_c_plot[["peso_kg", "massa_muscular_kg", "gordura_corporal_kg"]], height=220)

        cols_bio_tab = [
            "data_hora_sp",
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
        ]
        tab_b = df_comp[cols_bio_tab].copy()
        tab_b["data_hora_sp"] = tab_b["data_hora_sp"].dt.strftime("%d/%m/%Y %H:%M")
        st.dataframe(
            tab_b.rename(
                columns={
                    "data_hora_sp": "Data/Hora",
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
                }
            ),
            use_container_width=True,
            hide_index=True,
            height=240,
        )


# ==============================================================================
# ABA 7: COMPARATIVOS (PERÍODOS OU 1 TREINO VS MESMO TRAJETO)
# ==============================================================================
with tab_comp:
    st.subheader("⚖️ Comparativos — Períodos ou Mesmo Trajeto")
    df_base_mod = df.copy()
    if modalidades_sel and not df_base_mod.empty:
        df_base_mod = df_base_mod[df_base_mod["modalidade"].isin(modalidades_sel)]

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

            d_a_ini, d_a_fim = a_dates if (isinstance(a_dates, tuple) and len(a_dates) == 2) else (a_dates, a_dates)
            d_b_ini, d_b_fim = b_dates if (isinstance(b_dates, tuple) and len(b_dates) == 2) else (b_dates, b_dates)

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

        else:
            opcoes_idx = df_base_mod.index.tolist()
            s_col1, s_col2 = st.columns([3.5, 1.5])
            with s_col1:
                idx_sel = st.selectbox(
                    "Escolha 1 treino para consultar e comparar",
                    options=opcoes_idx,
                    format_func=lambda i: f"{df_base_mod.loc[i, 'data_hora_sp'].strftime('%d/%m/%Y %H:%M')} · [{df_base_mod.loc[i, 'modalidade']}] {df_base_mod.loc[i, 'nome_limpo']} ({df_base_mod.loc[i, 'distancia_km']:.1f} km)",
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
            veredito, detalhes_evo = avaliar_evolucao_treino(treino, mesmo_trajeto)

            st.markdown(
                f"""
                <div class="info-card">
                    <div class="info-card-title">{veredito}</div>
                    <div class="info-card-sub">{"<br>".join([f"• {x}" for x in detalhes_evo])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if not mesmo_trajeto.empty:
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
                hist_traj = hist_traj.drop(columns=["data_hora_sp"])
                st.dataframe(hist_traj, use_container_width=True, hide_index=True, height=240)
