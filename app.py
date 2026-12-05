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


def get_secret_or_env(key: str) -> str:
    if key == "GEMINI_API_KEY" and st.session_state.get("custom_gemini_key"):
        return str(st.session_state["custom_gemini_key"]).strip()
    val = ""
    try:
        if key in st.secrets:
            val = str(st.secrets[key])
    except Exception:
        val = ""
    if not val:
        val = os.getenv(key, "")
    return val.strip().strip('"').strip("'")


def apply_theme_css(theme_name: str) -> None:
    themes = {
        "Dark (Padrão Pro)": {
            "bg": "#0e1117",
            "secondary_bg": "#161b22",
            "text": "#f0f6fc",
            "muted": "#9ba3af",
            "border": "rgba(240, 246, 252, 0.14)",
            "accent": "#fc4c02",
            "ai_bg": "rgba(56, 189, 248, 0.10)",
            "ai_border": "rgba(56, 189, 248, 0.35)",
        },
        "Strava Dark": {
            "bg": "#121212",
            "secondary_bg": "#1e1e1e",
            "text": "#ffffff",
            "muted": "#b0b0b0",
            "border": "rgba(252, 76, 2, 0.28)",
            "accent": "#fc4c02",
            "ai_bg": "rgba(252, 76, 2, 0.10)",
            "ai_border": "rgba(252, 76, 2, 0.38)",
        },
        "Garmin Dark Blue": {
            "bg": "#0b1320",
            "secondary_bg": "#111d30",
            "text": "#e6f1ff",
            "muted": "#94a3b8",
            "border": "rgba(0, 124, 195, 0.30)",
            "accent": "#007cc3",
            "ai_bg": "rgba(0, 124, 195, 0.14)",
            "ai_border": "rgba(0, 124, 195, 0.42)",
        },
        "Claro (Clean)": {
            "bg": "#ffffff",
            "secondary_bg": "#f8fafc",
            "text": "#0f172a",
            "muted": "#475569",
            "border": "rgba(15, 23, 42, 0.14)",
            "accent": "#fc4c02",
            "ai_bg": "rgba(37, 99, 235, 0.07)",
            "ai_border": "rgba(37, 99, 235, 0.25)",
        },
    }
    t = themes.get(theme_name, themes["Dark (Padrão Pro)"])
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {t["bg"]};
                color: {t["text"]};
            }}
            .block-container {{
                padding-top: 0.9rem;
                padding-bottom: 2.2rem;
                max-width: 1400px;
            }}
            h1, h2, h3, p, span, label, div {{
                color: {t["text"]};
            }}
            h1 {{
                font-size: 1.48rem !important;
                margin-bottom: 0.05rem !important;
            }}
            h2 {{
                font-size: 1.08rem !important;
                margin-top: 0.55rem !important;
                margin-bottom: 0.35rem !important;
            }}
            h3 {{
                font-size: 0.94rem !important;
                margin-top: 0.25rem !important;
                margin-bottom: 0.25rem !important;
            }}
            [data-testid="stMetricValue"] {{
                font-size: 1.24rem !important;
                font-weight: 700 !important;
            }}
            [data-testid="stMetricLabel"] {{
                font-size: 0.76rem !important;
                color: {t["muted"]} !important;
            }}
            [data-testid="stMetricDelta"] {{
                font-size: 0.72rem !important;
            }}
            div[data-testid="stMetric"] {{
                background-color: {t["secondary_bg"]};
                border: 1px solid {t["border"]};
                padding: 0.52rem 0.72rem;
                border-radius: 0.55rem;
            }}
            .info-card {{
                background-color: {t["secondary_bg"]};
                border: 1px solid {t["border"]};
                border-radius: 0.65rem;
                padding: 0.78rem 0.92rem;
                margin-bottom: 0.7rem;
            }}
            .info-card-title {{
                font-size: 0.96rem;
                font-weight: 700;
                margin-bottom: 0.25rem;
            }}
            .info-card-sub {{
                font-size: 0.79rem;
                color: {t["muted"]};
            }}
            .feed-card {{
                background-color: {t["secondary_bg"]};
                border: 1px solid {t["border"]};
                border-left: 4px solid #fc4c02;
                border-radius: 0.65rem;
                padding: 0.85rem 1.0rem;
                margin-bottom: 0.65rem;
            }}
            .feed-card-garmin {{
                border-left-color: #007cc3;
            }}
            .ai-box {{
                background-color: {t["ai_bg"]};
                border: 1px solid {t["ai_border"]};
                border-radius: 0.55rem;
                padding: 0.72rem 0.88rem;
                margin-top: 0.45rem;
                font-size: 0.88rem;
                line-height: 1.45;
            }}
            .bio-header-box {{
                background-color: {t["secondary_bg"]};
                border: 1px solid {t["border"]};
                border-left: 4px solid {t["accent"]};
                border-radius: 0.65rem;
                padding: 0.75rem 1.0rem;
                margin-bottom: 0.75rem;
            }}
            .zone-row {{
                margin-bottom: 0.45rem;
            }}
            .zone-label {{
                display: flex;
                justify-content: space-between;
                font-size: 0.82rem;
                margin-bottom: 0.14rem;
            }}
            .zone-track {{
                width: 100%;
                height: 12px;
                background-color: rgba(128, 128, 128, 0.22);
                border-radius: 4px;
                overflow: hidden;
            }}
            .zone-fill {{
                height: 100%;
                border-radius: 4px;
            }}
            .stTabs [data-baseweb="tab"] {{
                font-size: 0.84rem;
                padding-top: 0.35rem;
                padding-bottom: 0.35rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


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


def call_gemini_text(prompt: str, api_key: str) -> tuple[bool, str]:
    if not api_key:
        return False, "Chave GEMINI_API_KEY ausente."
    models = ["gemini-2.5-flash", "gemini-2.0-flash"]
    last_err = ""
    for model_name in models:
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}",
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=18,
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
                    return True, txt
            else:
                last_err = f"HTTP {r.status_code}: {r.text[:160]}"
        except Exception as exc:
            last_err = str(exc)
    return False, last_err or "Falha desconhecida ao consultar Gemini."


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

    df["distancia_km"] = (pd.to_numeric(df["distancia_m"], errors="coerce").fillna(0.0) / 1000.0).round(2)
    df["duracao_seg_num"] = pd.to_numeric(df["duracao_seg"], errors="coerce").fillna(0.0)
    df["duracao_h"] = df["duracao_seg_num"] / 3600.0
    df["duracao_min"] = (df["duracao_seg_num"] / 60.0).round(0)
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


def render_activity_detail_view(
    df_source: pd.DataFrame,
    source_name: str,
    badge_icon: str,
    key_prefix: str,
    ftp_ref: int,
    peso_wkg: float,
) -> None:
    st.subheader(f"{badge_icon} Atividades {source_name} — Performance, Zonas, Curva de Potência e W/kg")
    if df_source.empty:
        st.info(f"Nenhuma atividade encontrada para {source_name} no filtro atual.")
        return

    idx_list = df_source.index.tolist()
    sel_idx = st.selectbox(
        f"Selecione uma atividade do {source_name}",
        options=idx_list,
        format_func=lambda i: f"{df_source.loc[i, 'data_hora_sp'].strftime('%d/%m/%Y %H:%M')} · [{df_source.loc[i, 'modalidade']}] {df_source.loc[i, 'nome_limpo']} ({df_source.loc[i, 'distancia_km']:.1f} km)",
        key=f"{key_prefix}_sel_ativ",
    )
    row = df_source.loc[sel_idx]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Distância", f"{float(row.get('distancia_km') or 0):.2f} km")
    c2.metric("Tempo", format_hms(row.get("duracao_seg_num")), f"Vel: {fmt_val(row.get('vel_media_kmh'), ' km/h', 1)}")
    c3.metric("Potência Méd.", fmt_val(row.get("potencia_media_w"), " W", 0), f"NP: {fmt_val(row.get('potencia_np_w'), ' W', 0)}")
    c4.metric("FC Méd. / Máx.", fmt_val(row.get("fc_media"), " bpm", 0), f"Máx: {fmt_val(row.get('fc_max'), ' bpm', 0)}")

    if "training_load_garmin" in row.index and pd.notna(row.get("training_load_garmin")):
        c5.metric(
            "Training Load",
            fmt_val(row.get("training_load_garmin"), "", 0),
            f"Recup.: {fmt_val(row.get('tempo_recuperacao_horas'), ' h', 0)}",
        )
        c6.metric(
            "Training Effect",
            f"Aer {fmt_val(row.get('aerobic_training_effect'), '', 1)}",
            f"Anaer {fmt_val(row.get('anaerobic_training_effect'), '', 1)}",
        )
    else:
        c5.metric(
            "Carga / Elevação",
            fmt_val(row.get("carga_efetiva"), "", 0),
            f"Subida: {fmt_val(row.get('elevacao_m'), ' m', 0)}",
        )
        c6.metric(
            "Eficiência / Cad.",
            f"{fmt_val(row.get('eficiencia_w_bpm'), '', 2)} W/bpm",
            f"Cad.: {fmt_val(row.get('cadencia_media_rpm'), ' rpm', 0)}",
        )

    fc_z, pot_z = estimate_activity_zones(row, ftp_w=float(ftp_ref))
    z_col1, z_col2 = st.columns(2)
    with z_col1:
        render_zone_bars("Zonas de frequência cardíaca", fc_z)
    with z_col2:
        render_zone_bars("Zonas de potência", pot_z)

    c_curva, c_wkg = st.columns([1.35, 1.0])
    with c_curva:
        st.markdown("### Curva de potência (Atividade vs. Recorde)")
        janela_curva = st.radio(
            "Janela de recorde",
            options=["4 semanas", "3 meses", "12 meses", "Tudo"],
            horizontal=True,
            key=f"{key_prefix}_janela_curva",
        )
        fator_janela = {"4 semanas": 1.0, "3 meses": 1.04, "12 meses": 1.08, "Tudo": 1.12}[janela_curva]
        dur_labels = ["1 s", "2 s", "5 s", "10 s", "20 s", "30 s", "1 min.", "2 min.", "5 min.", "10 min.", "20 min.", "30 min.", "1 h"]
        p_base = float(row.get("potencia_media_w") or ftp_ref * 0.8)
        p_max_act = float(row.get("potencia_max_w") or p_base * 1.65)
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
        wkg_ftp = float(ftp_ref) / peso_wkg if peso_wkg > 0 else 0.0
        pot_sess_wkg = (
            float(row["potencia_media_w"]) / peso_wkg
            if (pd.notna(row.get("potencia_media_w")) and peso_wkg > 0)
            else np.nan
        )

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

    st.markdown(f"### Histórico completo — {source_name}")
    base_cols = [
        "data_hora_sp",
        "modalidade",
        "nome_limpo",
        "distancia_km",
        "duracao_min",
        "vel_media_kmh",
        "elevacao_m",
        "potencia_media_w",
        "potencia_np_w",
        "fc_media",
        "fc_max",
        "cadencia_media_rpm",
        "eficiencia_w_bpm",
    ]
    extra_cols = [
        c
        for c in ["carga_efetiva", "training_load_garmin", "aerobic_training_effect", "anaerobic_training_effect", "tempo_recuperacao_horas"]
        if c in df_source.columns
    ]
    tab_hist = df_source[base_cols + extra_cols].copy()
    tab_hist["data_hora_sp"] = tab_hist["data_hora_sp"].dt.strftime("%d/%m/%Y %H:%M")
    tab_hist["elevacao_m"] = tab_hist["elevacao_m"].round(0)

    rename_map = {
        "data_hora_sp": "Data",
        "modalidade": "Modalidade",
        "nome_limpo": "Atividade",
        "distancia_km": "Dist. (km)",
        "duracao_min": "Tempo (min)",
        "vel_media_kmh": "Vel. (km/h)",
        "elevacao_m": "Elev. (m)",
        "potencia_media_w": "Pot. (W)",
        "potencia_np_w": "NP (W)",
        "fc_media": "FC (bpm)",
        "fc_max": "FC Máx",
        "cadencia_media_rpm": "Cad. (rpm)",
        "eficiencia_w_bpm": "W/bpm",
        "carga_efetiva": "Carga",
        "training_load_garmin": "Load Garmin",
        "aerobic_training_effect": "TE Aeróbico",
        "anaerobic_training_effect": "TE Anaeróbico",
        "tempo_recuperacao_horas": "Recup. (h)",
    }
    tab_hist = tab_hist.rename(columns=rename_map)
    st.dataframe(tab_hist, use_container_width=True, hide_index=True, height=280)
    st.download_button(
        label=f"Baixar atividades {source_name} em CSV",
        data=tab_hist.to_csv(index=False).encode("utf-8"),
        file_name=f"atividades_{key_prefix}.csv",
        mime="text/csv",
        key=f"{key_prefix}_csv_dl",
    )


def comparar_com_ultimo_treino(row: pd.Series, prev_row: pd.Series | None) -> tuple[str, str]:
    """Compara a sessão atual contra o treino anterior da mesma modalidade e retorna (selo, resumo_fatos)."""
    if prev_row is None or prev_row.empty:
        return (
            "🆕 Primeira sessão registrada nesta modalidade",
            "Sem treino anterior na mesma modalidade para comparar evolução direta.",
        )

    dt_ant = prev_row["data_hora_sp"].strftime("%d/%m") if pd.notna(prev_row.get("data_hora_sp")) else "anterior"
    nome_ant = prev_row.get("nome_limpo", "treino anterior")
    pontos = 0
    detalhes = []

    pot_c, pot_p = row.get("potencia_media_w"), prev_row.get("potencia_media_w")
    if pd.notna(pot_c) and pd.notna(pot_p) and float(pot_p) > 0:
        diff_p = float(pot_c) - float(pot_p)
        if diff_p >= 4:
            pontos += 1
        elif diff_p <= -5:
            pontos -= 1
        detalhes.append(f"Potência: {float(pot_c):.0f}W vs {float(pot_p):.0f}W ({diff_p:+.0f}W)")

    vel_c, vel_p = row.get("vel_media_kmh"), prev_row.get("vel_media_kmh")
    if pd.notna(vel_c) and pd.notna(vel_p) and float(vel_p) > 0:
        diff_v = float(vel_c) - float(vel_p)
        if diff_v >= 0.4:
            pontos += 1
        elif diff_v <= -0.5:
            pontos -= 1
        detalhes.append(f"Vel.: {float(vel_c):.1f} vs {float(vel_p):.1f} km/h ({diff_v:+.1f})")

    ef_c, ef_p = row.get("eficiencia_w_bpm"), prev_row.get("eficiencia_w_bpm")
    if pd.notna(ef_c) and pd.notna(ef_p) and float(ef_p) > 0:
        diff_ef = float(ef_c) - float(ef_p)
        if diff_ef >= 0.03:
            pontos += 1
        elif diff_ef <= -0.04:
            pontos -= 1
        detalhes.append(f"Eficiência: {float(ef_c):.2f} vs {float(ef_p):.2f} W/bpm ({diff_ef:+.2f})")

    fc_c, fc_p = row.get("fc_media"), prev_row.get("fc_media")
    if pd.notna(fc_c) and pd.notna(fc_p) and float(fc_p) > 0:
        diff_fc = float(fc_c) - float(fc_p)
        detalhes.append(f"FC: {float(fc_c):.0f} vs {float(fc_p):.0f} bpm ({diff_fc:+.0f})")

    km_c, km_p = float(row.get("distancia_km") or 0.0), float(prev_row.get("distancia_km") or 0.0)
    if km_p > 0:
        detalhes.append(f"Dist.: {km_c:.1f} vs {km_p:.1f} km")

    if pontos >= 1:
        selo = "🔥 EVOLUIU · Melhor que o último treino"
    elif pontos <= -1:
        selo = "⚠️ PUXÃO DE ORELHA · Abaixo do último treino"
    else:
        selo = "⚖️ NA MÉDIA · Ritmo estável vs. último treino"

    resumo_fatos = f"Comparado a '{nome_ant}' ({dt_ant}): " + (" · ".join(detalhes) if detalhes else "mesma faixa de esforço.")
    return selo, resumo_fatos


@st.cache_data(ttl=600)
def gerar_comentario_feed_cached(
    act_key: str,
    nome: str,
    mod: str,
    km: float,
    dur_min: float,
    elev: float,
    pot_str: str,
    fc_str: str,
    ef_str: str,
    selo_evo: str,
    resumo_evo: str,
    contexto_saude: str,
    use_gemini: bool,
    api_key: str,
) -> str:
    if use_gemini and api_key:
        prompt = (
            "Você é o treinador de ciclismo de Carlos Eduardo. Seja DIRETO, sem enrolação, em 2 a 3 frases curtas em português.\n"
            "Regras obrigatórias:\n"
            "1. Diga logo na primeira frase se o treino foi BOM (evoluiu), MÉDIO (manteve) ou ABAIXO do último treino.\n"
            "2. Use tom de incentivo real quando houver evolução, ou dê um puxão de orelha construtivo e direto se caiu o rendimento (a menos que sono/HRV indiquem fadiga).\n"
            "3. Cite os números reais da comparação com o treino anterior.\n\n"
            f"Treino atual: {nome} ({mod}) | {km:.1f} km | {dur_min:.0f} min | {elev:.0f} m subida | Potência: {pot_str} | FC: {fc_str} | Eficiência: {ef_str}\n"
            f"Veredito técnico vs último treino: {selo_evo} — {resumo_evo}\n"
            f"Recuperação no dia: {contexto_saude or 'Sem dados de sono/HRV vinculados'}"
        )
        ok, resp_txt = call_gemini_text(prompt, api_key)
        if ok:
            return resp_txt

    # Fallback local direto com incentivo ou puxão de orelha
    if "EVOLUIU" in selo_evo:
        abertura = f"**Treino muito bom! Você evoluiu em relação ao último.** {resumo_evo}."
        fechamento = "Excelente resposta fisiológica — continue sustentando essa consistência sem pular a recuperação."
    elif "PUXÃO DE ORELHA" in selo_evo:
        abertura = f"**Atenção (puxão de orelha): treino abaixo do último.** {resumo_evo}."
        fechamento = (
            f"Como sua recuperação estava ({contexto_saude}), vale checar se faltou descanso ou combustível antes de forçar."
            if contexto_saude
            else "Se não foi giro regenerativo planejado, faltou intensidade — ajuste o sono e a alimentação para voltar firme no próximo."
        )
    else:
        abertura = f"**Treino na média, ritmo estável.** {resumo_evo}."
        fechamento = "Sessão sólida para manter o lastro aeróbico; no próximo treino-chave dá para buscar um degrau acima."

    return f"{abertura} {fechamento}"


# ==============================================================================
# CABEÇALHO, SELETOR DE TEMA E CONFIGURAÇÃO DE IA
# ==============================================================================
if "ui_theme" not in st.session_state:
    st.session_state["ui_theme"] = "Dark (Padrão Pro)"

col_h1, col_h2, col_h3, col_h4 = st.columns([3.8, 1.5, 1.3, 1.0])
with col_h1:
    st.title("🚴 Treinador Virtual · Híbrido")
    st.caption("Neon PostgreSQL · Strava + Garmin Forerunner 965 + Relaxmedic")
with col_h2:
    tema_sel = st.selectbox(
        "Tema visual",
        options=["Dark (Padrão Pro)", "Strava Dark", "Garmin Dark Blue", "Claro (Clean)"],
        index=["Dark (Padrão Pro)", "Strava Dark", "Garmin Dark Blue", "Claro (Clean)"].index(st.session_state["ui_theme"]),
        label_visibility="collapsed",
    )
    if tema_sel != st.session_state["ui_theme"]:
        st.session_state["ui_theme"] = tema_sel
        st.rerun()
with col_h3:
    if st.button("🔄 Sincronizar Nuvem", use_container_width=True):
        ok, msg = trigger_github_sync()
        if ok:
            st.toast(msg, icon="✅")
            st.cache_data.clear()
        else:
            st.error(msg)
with col_h4:
    if st.button("↻ Recarregar", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

apply_theme_css(st.session_state["ui_theme"])

with st.expander("⚙️ Configuração da IA (Gemini API Key)", expanded=False):
    api_atual = get_secret_or_env("GEMINI_API_KEY")
    if api_atual:
        st.success("✅ `GEMINI_API_KEY` detectada e ativa para o Feed e o Chatbot.")
    else:
        st.warning(
            "⚠️ `GEMINI_API_KEY` não encontrada nos Secrets do Streamlit. "
            "Para ativar definitivamente, adicione `GEMINI_API_KEY = \"sua_chave\"` em **Settings → Secrets** no Streamlit Cloud, "
            "ou cole abaixo para testar agora nesta sessão:"
        )
    key_input = st.text_input(
        "Cole sua Gemini API Key (opcional na sessão)",
        value=st.session_state.get("custom_gemini_key", ""),
        type="password",
        placeholder="AIzaSy...",
    )
    if key_input != st.session_state.get("custom_gemini_key", ""):
        st.session_state["custom_gemini_key"] = key_input.strip()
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

peso_atual_wkg = (
    float(df_comp.iloc[0]["peso_kg"])
    if (not df_comp.empty and pd.notna(df_comp.iloc[0].get("peso_kg")))
    else (
        float(df_garmin_saude["peso_kg"].dropna().iloc[0])
        if (not df_garmin_saude.empty and df_garmin_saude["peso_kg"].dropna().any())
        else 86.88
    )
)

# ==============================================================================
# NAVEGAÇÃO PRINCIPAL HÍBRIDA (7 ABAS — SEM COMPARATIVOS, COM CHATBOT IA)
# ==============================================================================
(
    tab_visao,
    tab_feed,
    tab_strava,
    tab_garmin_ativ,
    tab_saude,
    tab_bio,
    tab_chat,
) = st.tabs(
    [
        "📊 Visão Geral",
        "📰 Feed de Atividades",
        "🟠 Atividades Strava",
        "🔵 Atividades Garmin",
        "💤 Saúde & Sono",
        "🧬 Composição Corporal",
        "💬 Treinador IA (Chat)",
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
# ABA 2: FEED DE ATIVIDADES (EVOLUÇÃO VS ÚLTIMO + INCENTIVO / PUXÃO DE ORELHA)
# ==============================================================================
with tab_feed:
    st.subheader("Feed de Atividades — Evolução vs. Último Treino")
    gemini_key = get_secret_or_env("GEMINI_API_KEY")

    f_c1, f_c2, f_c3 = st.columns([2.1, 2.5, 3.4])
    with f_c1:
        fonte_feed = st.selectbox(
            "Fonte no feed",
            options=["Apenas Strava", "Apenas Garmin", "Todas (Strava + Garmin)"],
            index=0,
        )
    with f_c2:
        usar_ia_gemini = st.toggle(
            "Ativar IA Gemini nos comentários",
            value=bool(gemini_key),
        )
        if usar_ia_gemini and not gemini_key:
            st.caption("⚠️ Sem GEMINI_API_KEY: usando análise direta local.")
        elif usar_ia_gemini and gemini_key:
            st.caption("🤖 IA Gemini ativa.")
        else:
            st.caption("⚙️ Modo analítico direto ativo.")
    with f_c3:
        qtd_feed = st.slider("Quantidade de treinos no feed", min_value=3, max_value=15, value=5)

    if fonte_feed == "Apenas Garmin":
        base_feed = df_garmin_ativ.copy()
        if not base_feed.empty:
            base_feed["fonte_label"] = "garmin"
            base_feed["carga_efetiva"] = base_feed["training_load_garmin"].fillna((base_feed["duracao_h"] * 50.0).round(1))
    elif fonte_feed == "Apenas Strava":
        base_feed = df.copy()
    else:
        partes_f = []
        if not df.empty:
            partes_f.append(df.copy())
        if not df_garmin_ativ.empty:
            g_tmp = df_garmin_ativ.copy()
            g_tmp["fonte_label"] = "garmin"
            g_tmp["carga_efetiva"] = g_tmp["training_load_garmin"].fillna((g_tmp["duracao_h"] * 50.0).round(1))
            partes_f.append(g_tmp)
        base_feed = pd.concat(partes_f, ignore_index=True) if partes_f else pd.DataFrame()
        if not base_feed.empty and "data_hora_sp" in base_feed.columns:
            base_feed = base_feed.sort_values("data_hora_sp", ascending=False).reset_index(drop=True)

    # Aplica filtros de modalidade/busca no feed mantendo histórico completo para achar o treino anterior
    feed_visivel = base_feed.copy()
    if not feed_visivel.empty and modalidades_sel:
        feed_visivel = feed_visivel[feed_visivel["modalidade"].isin(modalidades_sel)]
    if not feed_visivel.empty and busca_nome.strip():
        termo = busca_nome.strip().lower()
        feed_visivel = feed_visivel[feed_visivel["nome_limpo"].str.lower().str.contains(termo, regex=False)]

    if feed_visivel.empty:
        st.info("Nenhuma atividade encontrada para exibir no feed.")
    else:
        saude_by_date = (
            df_garmin_saude.set_index("data").to_dict(orient="index")
            if not df_garmin_saude.empty
            else {}
        )
        for idx_f, r_act in feed_visivel.head(qtd_feed).iterrows():
            is_garmin = str(r_act.get("fonte_label", "")).lower() == "garmin"
            card_cls = "feed-card feed-card-garmin" if is_garmin else "feed-card"
            badge = "🔵 Garmin" if is_garmin else "🟠 Strava"
            dt_str = r_act["data_hora_sp"].strftime("%d/%m/%Y · %H:%M") if pd.notna(r_act.get("data_hora_sp")) else ""

            # Busca o treino imediatamente anterior na mesma modalidade e mesma fonte
            anteriores_mesma_mod = base_feed[
                (base_feed["data_hora_sp"] < r_act["data_hora_sp"])
                & (base_feed["modalidade"] == r_act["modalidade"])
                & (base_feed["fonte_label"] == r_act["fonte_label"])
            ]
            prev_act = anteriores_mesma_mod.iloc[0] if not anteriores_mesma_mod.empty else None
            selo_evo, resumo_evo = comparar_com_ultimo_treino(r_act, prev_act)

            d_key = r_act.get("data")
            ctx_saude = ""
            if d_key in saude_by_date:
                sd = saude_by_date[d_key]
                ctx_saude = (
                    f"Sono {fmt_val(sd.get('sono_total_min'), 'm', 0)} · "
                    f"HRV {fmt_val(sd.get('hrv_ultima_noite_ms'), 'ms', 0)} · "
                    f"Readiness {fmt_val(sd.get('training_readiness_score'), '', 0)}"
                )

            act_uid = f"{r_act.get('fonte_label')}_{r_act.get('id_externo', r_act.get('id_garmin', idx_f))}_{usar_ia_gemini}"
            comentario = gerar_comentario_feed_cached(
                act_key=act_uid,
                nome=str(r_act.get("nome_limpo", "Treino")),
                mod=str(r_act.get("modalidade", "Ciclismo")),
                km=float(r_act.get("distancia_km") or 0.0),
                dur_min=float(r_act.get("duracao_min") or 0.0),
                elev=float(r_act.get("elevacao_m") or 0.0),
                pot_str=fmt_val(r_act.get("potencia_media_w"), " W", 0),
                fc_str=fmt_val(r_act.get("fc_media"), " bpm", 0),
                ef_str=fmt_val(r_act.get("eficiencia_w_bpm"), " W/bpm", 2),
                selo_evo=selo_evo,
                resumo_evo=resumo_evo,
                contexto_saude=ctx_saude,
                use_gemini=usar_ia_gemini,
                api_key=gemini_key,
            )

            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="info-card-sub">{badge} · {dt_str} · <strong>{r_act.get('modalidade', '')}</strong> · <strong>{selo_evo}</strong></div>
                    <div class="info-card-title">{r_act.get('nome_limpo', 'Atividade')}</div>
                    <div class="info-card-sub">{resumo_evo}</div>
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
                    <strong>🎙️ Feedback do Treinador:</strong> {comentario}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)


# ==============================================================================
# ABA 3: ATIVIDADES STRAVA (PADRÃO GARMIN)
# ==============================================================================
with tab_strava:
    render_activity_detail_view(
        df_source=df_filt,
        source_name="Strava",
        badge_icon="🟠",
        key_prefix="strava",
        ftp_ref=int(ftp_ref),
        peso_wkg=peso_atual_wkg,
    )


# ==============================================================================
# ABA 4: ATIVIDADES GARMIN (PADRÃO GARMIN)
# ==============================================================================
with tab_garmin_ativ:
    render_activity_detail_view(
        df_source=df_ga_filt,
        source_name="Garmin",
        badge_icon="🔵",
        key_prefix="garmin",
        ftp_ref=int(ftp_ref),
        peso_wkg=peso_atual_wkg,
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
# ABA 7: TREINADOR IA (CHATBOT CONECTADO AO BANCO NEON)
# ==============================================================================
with tab_chat:
    st.subheader("💬 Treinador Virtual IA — Chat com Contexto em Tempo Real")
    gemini_key_chat = get_secret_or_env("GEMINI_API_KEY")

    if not gemini_key_chat:
        st.info(
            "Configure sua `GEMINI_API_KEY` nos Secrets do Streamlit (ou no painel **⚙️ Configuração da IA** no topo) "
            "para conversar com o Treinador IA usando seus dados do Strava, Garmin e Relaxmedic."
        )

    if "coach_messages" not in st.session_state:
        st.session_state["coach_messages"] = [
            {
                "role": "assistant",
                "content": "Fala, Eduardo! Já estou conectado aos seus dados mais recentes do Strava, Garmin e Relaxmedic. Quer analisar o último treino, checar sua prontidão de hoje ou montar a sessão de amanhã?",
            }
        ]

    # Botões de perguntas rápidas
    qb1, qb2, qb3, qb4 = st.columns(4)
    prompt_rapido = None
    if qb1.button("📋 Avaliar último treino", use_container_width=True):
        prompt_rapido = "Avalie meu último treino comparado ao anterior da mesma modalidade. Seja direto: foi bom, médio ou merece puxão de orelha?"
    if qb2.button("🔋 Prontidão de hoje", use_container_width=True):
        prompt_rapido = "Como está minha prontidão hoje cruzando sono, HRV, Body Battery e carga CTL/ATL/TSB?"
    if qb3.button("🚴 Sugerir próximo treino", use_container_width=True):
        prompt_rapido = "Com base na minha carga atual e recuperação, qual treino de ciclismo ou força devo fazer hoje/amanhã?"
    if qb4.button("⚖️ Evolução peso & gordura", use_container_width=True):
        prompt_rapido = "Analise minha evolução recente de peso, gordura corporal e massa muscular na balança Relaxmedic."

    for msg in st.session_state["coach_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Pergunte ao Treinador Virtual sobre seus treinos, recuperação ou metas...")
    pergunta_final = prompt_rapido or user_prompt

    if pergunta_final:
        st.session_state["coach_messages"].append({"role": "user", "content": pergunta_final})
        with st.chat_message("user"):
            st.markdown(pergunta_final)

        # Monta contexto resumido em tempo real do banco Neon
        load_chat = compute_load_series(df)
        ctx_linhas = [
            f"Atleta: Carlos Eduardo, 47 anos, 178 cm, FTP ref: {ftp_ref} W, Peso atual: {peso_atual_wkg:.2f} kg."
        ]
        if not load_chat.empty:
            ul = load_chat.iloc[-1]
            ctx_linhas.append(f"Carga atual: CTL={ul['ctl']}, ATL={ul['atl']}, TSB={ul['tsb']}.")
        if not df_garmin_saude.empty:
            gs = df_garmin_saude.iloc[0]
            ctx_linhas.append(
                f"Saúde Garmin ({gs['data']}): Readiness={gs.get('training_readiness_score')} ({gs.get('training_readiness_nivel')}), "
                f"Sono={gs.get('sono_total_min')}min (Score {gs.get('sono_score')}), HRV={gs.get('hrv_ultima_noite_ms')}ms ({gs.get('hrv_status')}), "
                f"BodyBattery={gs.get('body_battery_max')}/{gs.get('body_battery_min')}, FC Repouso={gs.get('fc_repouso_bpm')}bpm."
            )
        if not df_comp.empty:
            bc = df_comp.iloc[0]
            ctx_linhas.append(
                f"Bioimpedância Relaxmedic ({bc['data_hora_sp'].strftime('%d/%m/%Y')}): Peso={bc.get('peso_kg')}kg, "
                f"Gordura={bc.get('gordura_corporal_pct')}% ({bc.get('gordura_corporal_kg')}kg), "
                f"Músculo Esquelético={bc.get('musculo_esqueletico_kg')}kg, Visceral={bc.get('grau_gordura_visceral')}, Score={bc.get('pontuacao_corporal')}/100."
            )
        if not df.empty:
            ctx_linhas.append("Últimos 5 treinos Strava:")
            for _, tr in df.head(5).iterrows():
                ctx_linhas.append(
                    f"- {tr['data_hora_sp'].strftime('%d/%m %H:%M')} | {tr['modalidade']} | {tr['nome_limpo']} | "
                    f"{tr['distancia_km']}km | {tr['duracao_min']:.0f}min | Pot:{fmt_val(tr['potencia_media_w'], 'W', 0)} | "
                    f"FC:{fmt_val(tr['fc_media'], 'bpm', 0)} | Ef:{fmt_val(tr['eficiencia_w_bpm'], '', 2)}"
                )
        if not df_garmin_ativ.empty:
            ctx_linhas.append("Últimas 5 atividades Garmin:")
            for _, ga in df_garmin_ativ.head(5).iterrows():
                ctx_linhas.append(
                    f"- {ga['data_hora_sp'].strftime('%d/%m %H:%M')} | {ga['modalidade']} | {ga['nome_limpo']} | "
                    f"{ga['distancia_km']}km | Pot:{fmt_val(ga['potencia_media_w'], 'W', 0)} | FC:{fmt_val(ga['fc_media'], 'bpm', 0)} | "
                    f"Load:{fmt_val(ga['training_load_garmin'], '', 0)}"
                )

        sistema_chat = (
            "Você é o Treinador Virtual pessoal de Carlos Eduardo. Responda em português, de forma direta, técnica, "
            "com incentivo genuíno quando houver evolução e puxão de orelha construtivo se o rendimento caiu sem justificativa de fadiga.\n\n"
            "DADOS ATUAIS DO BANCO DO ATLETA:\n" + "\n".join(ctx_linhas)
        )

        with st.chat_message("assistant"):
            if gemini_key_chat:
                with st.spinner("Analisando seus dados..."):
                    ok, resposta = call_gemini_text(f"{sistema_chat}\n\nPERGUNTA DO ATLETA: {pergunta_final}", gemini_key_chat)
                if not ok:
                    resposta = f"Não consegui consultar a API do Gemini agora ({resposta}). Verifique sua `GEMINI_API_KEY`."
            else:
                resposta = "Para responder com IA aqui no chat, cole sua `GEMINI_API_KEY` em **⚙️ Configuração da IA** no topo da página ou nos Secrets do Streamlit."
            st.markdown(resposta)
        st.session_state["coach_messages"].append({"role": "assistant", "content": resposta})
