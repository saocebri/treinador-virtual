import numpy as np
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
            padding-top: 1.1rem;
            padding-bottom: 2rem;
            max-width: 1360px;
        }
        h1 {
            font-size: 1.5rem !important;
            margin-bottom: 0.1rem !important;
        }
        h2 {
            font-size: 1.1rem !important;
            margin-top: 0.35rem !important;
            margin-bottom: 0.35rem !important;
        }
        h3 {
            font-size: 0.96rem !important;
            margin-top: 0.25rem !important;
            margin-bottom: 0.25rem !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.28rem !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.76rem !important;
        }
        [data-testid="stMetricDelta"] {
            font-size: 0.73rem !important;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.06);
            border: 1px solid rgba(128, 128, 128, 0.16);
            padding: 0.5rem 0.7rem;
            border-radius: 0.5rem;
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


def style_fig(fig, height: int = 290):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""),
        font=dict(size=11),
    )
    return fig


def fmt_delta(curr: float, prev: float, suffix: str = "", dec: int = 1) -> str | None:
    if prev is None or pd.isna(prev) or prev == 0 or pd.isna(curr):
        return None
    diff = curr - prev
    pct = (diff / abs(prev)) * 100
    sinal = "+" if diff >= 0 else ""
    return f"{sinal}{diff:,.{dec}f}{suffix} ({sinal}{pct:.0f}% vs ant.)"


# Cabeçalho enxuto
col_h1, col_h2 = st.columns([5, 1])
with col_h1:
    st.title("🚴 Treinador Virtual")
    st.caption("Painel de treinos · Neon PostgreSQL + Strava")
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
    periodo_label = st.selectbox("Período", list(periodo_map.keys()), index=2)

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

# Abas principais
tab_dash, tab_evol, tab_perf, tab_query = st.tabs(
    [
        "📊 Dashboard",
        "📈 Evolução & Carga",
        "⚡ Potência, FC & Eficiência",
        "🔎 Consulta & Histórico",
    ]
)

# ==============================================================================
# ABA 1: DASHBOARD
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

    k1.metric("Distância", f"{dist_atual:,.1f} km", fmt_delta(dist_atual, dist_ant, " km", 1))
    k2.metric("Tempo", f"{tempo_atual:,.1f} h", fmt_delta(tempo_atual, tempo_ant, " h", 1))
    k3.metric("Altimetria", f"{elev_atual:,.0f} m", fmt_delta(elev_atual, elev_ant, " m", 0))
    k4.metric("Sessões", f"{sess_atual}", fmt_delta(sess_atual, sess_ant, "", 0))
    k5.metric("Potência Méd.", f"{pot_atual:.0f} W" if pd.notna(pot_atual) else "—", fmt_delta(pot_atual, pot_ant, " W", 0))
    k6.metric("FC Média", f"{fc_atual:.0f} bpm" if pd.notna(fc_atual) else "—")

    st.write("")
    c_left, c_right = st.columns([1.4, 1.0])

    with c_left:
        st.subheader("Volume semanal por modalidade (km)")
        if not df_filt.empty:
            sem_df = (
                df_filt.groupby(["semana", "modalidade"], as_index=False)["distancia_km"]
                .sum()
                .sort_values("semana")
            )
            fig_d1 = px.bar(
                sem_df,
                x="semana",
                y="distancia_km",
                color="modalidade",
                labels={"semana": "Semana", "distancia_km": "km", "modalidade": ""},
            )
            st.plotly_chart(style_fig(fig_d1, height=270), use_container_width=True)
        else:
            st.info("Sem registros no filtro selecionado.")

    with c_right:
        st.subheader("Distribuição por modalidade (tempo em h)")
        if not df_filt.empty:
            mod_df = (
                df_filt.groupby("modalidade", as_index=False)
                .agg(horas=("duracao_h", "sum"), km=("distancia_km", "sum"), treinos=("id_externo", "count"))
                .sort_values("horas", ascending=False)
            )
            fig_d2 = px.pie(
                mod_df,
                values="horas",
                names="modalidade",
                hole=0.45,
            )
            fig_d2.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(style_fig(fig_d2, height=270), use_container_width=True)
        else:
            st.info("Sem dados para exibir.")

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
        st.dataframe(ultimas, use_container_width=True, hide_index=True, height=260)


# ==============================================================================
# ABA 2: EVOLUÇÃO & CARGA
# ==============================================================================
with tab_evol:
    e1, e2 = st.columns(2)

    with e1:
        st.subheader("Horas de treino por semana")
        if not df_filt.empty:
            h_sem = (
                df_filt.groupby(["semana", "modalidade"], as_index=False)["duracao_h"]
                .sum()
                .sort_values("semana")
            )
            fig_e1 = px.bar(
                h_sem,
                x="semana",
                y="duracao_h",
                color="modalidade",
                labels={"semana": "Semana", "duracao_h": "Horas", "modalidade": ""},
            )
            st.plotly_chart(style_fig(fig_e1, height=270), use_container_width=True)

    with e2:
        st.subheader("Ganho de elevação por semana (m)")
        if not df_filt.empty:
            el_sem = (
                df_filt.groupby("semana", as_index=False)["elevacao_m"]
                .sum()
                .sort_values("semana")
            )
            fig_e2 = px.area(
                el_sem,
                x="semana",
                y="elevacao_m",
                markers=True,
                labels={"semana": "Semana", "elevacao_m": "Elevação (m)"},
            )
            st.plotly_chart(style_fig(fig_e2, height=270), use_container_width=True)

    st.subheader("Carga Crônica (CTL), Carga Aguda (ATL) e Equilíbrio (TSB)")
    st.caption("CTL = tendência ~42 dias · ATL = fadiga recente ~7 dias · TSB positivo indica maior prontidão/frescor.")
    load_df = compute_load_series(df_base_mod)
    if not load_df.empty:
        if dias is not None:
            load_view = load_df[load_df["data"] >= (hoje_sp - pd.Timedelta(days=max(dias, 60)))]
        else:
            load_view = load_df

        fig_load = go.Figure()
        fig_load.add_trace(
            go.Scatter(x=load_view["data"], y=load_view["ctl"], name="CTL (Base/Crônica)", mode="lines")
        )
        fig_load.add_trace(
            go.Scatter(x=load_view["data"], y=load_view["atl"], name="ATL (Fadiga/Aguda)", mode="lines")
        )
        fig_load.add_trace(
            go.Bar(x=load_view["data"], y=load_view["tsb"], name="TSB (Equilíbrio)", opacity=0.35)
        )
        st.plotly_chart(style_fig(fig_load, height=300), use_container_width=True)


# ==============================================================================
# ABA 3: POTÊNCIA, FC & EFICIÊNCIA (Cards de evolução + Barras verticais + Linha)
# ==============================================================================
with tab_perf:
    # Cards superiores com evolução vs período anterior e Min / Avg / Max de cadência
    c1, c2, c3, c4, c5 = st.columns(5)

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

    c1.metric(
        "Potência Média",
        f"{pot_med_curr:.0f} W" if pd.notna(pot_med_curr) else "—",
        fmt_delta(pot_med_curr, pot_med_prev, " W", 0),
    )
    c2.metric(
        "Potência NP Média",
        f"{pot_np_curr:.0f} W" if pd.notna(pot_np_curr) else "—",
        fmt_delta(pot_np_curr, pot_np_prev, " W", 0),
    )
    c3.metric(
        "Eficiência (W/bpm)",
        f"{ef_curr:.2f}" if pd.notna(ef_curr) else "—",
        fmt_delta(ef_curr, ef_prev, "", 2),
    )
    c4.metric(
        "FC Média",
        f"{fc_med_curr:.0f} bpm" if pd.notna(fc_med_curr) else "—",
        fmt_delta(fc_med_curr, fc_med_prev, " bpm", 0),
    )
    if not cad_valid.empty:
        cad_avg = cad_valid.mean()
        cad_min = cad_valid.min()
        cad_max = cad_valid.max()
        cad_prev_avg = cad_prev_valid.mean() if not cad_prev_valid.empty else np.nan
        delta_cad = fmt_delta(cad_avg, cad_prev_avg, " rpm", 0)
        sub_cad = f"Mín {cad_min:.0f} · Máx {cad_max:.0f} rpm"
        c5.metric(
            "Cadência (Méd / Mín / Máx)",
            f"{cad_avg:.0f} rpm",
            delta_cad if delta_cad else sub_cad,
        )
        if delta_cad:
            c5.caption(sub_cad)
    else:
        c5.metric("Cadência (Méd / Mín / Máx)", "—")

    st.write("")
    p1, p2 = st.columns(2)

    # Gráfico 1: Barras verticais separadas por tipo de modalidade
    with p1:
        st.subheader("Potência por tipo de treino (W)")
        df_pot_mod = (
            df_filt.groupby("modalidade", as_index=False)
            .agg(
                pot_media=("potencia_media_w", "mean"),
                pot_np=("potencia_np_w", "mean"),
                fc_media=("fc_media", "mean"),
                sessoes=("id_externo", "count"),
            )
            .dropna(subset=["pot_media"])
            .sort_values("pot_media", ascending=False)
        )
        if not df_pot_mod.empty:
            df_bar_melt = df_pot_mod.melt(
                id_vars=["modalidade"],
                value_vars=["pot_media", "pot_np"],
                var_name="metrica",
                value_name="watts",
            ).dropna(subset=["watts"])
            df_bar_melt["metrica"] = df_bar_melt["metrica"].map(
                {"pot_media": "Potência Média (W)", "pot_np": "Potência NP (W)"}
            )
            df_bar_melt["watts"] = df_bar_melt["watts"].round(0)

            fig_p1 = px.bar(
                df_bar_melt,
                x="modalidade",
                y="watts",
                color="metrica",
                barmode="group",
                text="watts",
                labels={"modalidade": "Modalidade", "watts": "Watts (W)", "metrica": ""},
            )
            fig_p1.update_traces(textposition="outside")
            fig_p1.update_yaxes(range=[0, df_bar_melt["watts"].max() * 1.18])
            st.plotly_chart(style_fig(fig_p1, height=310), use_container_width=True)
        else:
            st.info("Sem sessões com potência registrada no período.")

    # Gráfico 2: Linha de evolução temporal (Eficiência W/bpm ou Potência Média)
    with p2:
        st.subheader("Evolução da Eficiência (W/bpm) por data")
        df_ef = df_filt.dropna(subset=["eficiencia_w_bpm"]).sort_values("data_hora_sp").copy()
        if not df_ef.empty:
            fig_p2 = px.line(
                df_ef,
                x="data_hora_sp",
                y="eficiencia_w_bpm",
                color="modalidade",
                markers=True,
                hover_data=["nome_atividade", "potencia_media_w", "fc_media"],
                labels={"data_hora_sp": "Data", "eficiencia_w_bpm": "Eficiência (W/bpm)", "modalidade": ""},
            )
            fig_p2.update_traces(line=dict(width=2.2), marker=dict(size=7))
            st.plotly_chart(style_fig(fig_p2, height=310), use_container_width=True)
        else:
            st.info("Sem sessões com potência e FC médias para calcular W/bpm.")

    # Resumo por modalidade (Cadência Mín / Média / Máx + FC e Potência)
    st.subheader("Resumo de performance e cadência por modalidade")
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
        resumo_mod = resumo_mod.rename(
            columns={
                "modalidade": "Modalidade",
                "sessoes": "Sessões",
                "pot_media": "Pot. Méd (W)",
                "pot_max": "Pot. Máx (W)",
                "fc_media": "FC Méd (bpm)",
                "ef_media": "W/bpm",
                "cad_min": "Cad. Mín (rpm)",
                "cad_media": "Cad. Méd (rpm)",
                "cad_max": "Cad. Máx (rpm)",
            }
        )
        for col_r in ["Pot. Méd (W)", "Pot. Máx (W)", "FC Méd (bpm)", "Cad. Mín (rpm)", "Cad. Méd (rpm)", "Cad. Máx (rpm)"]:
            resumo_mod[col_r] = resumo_mod[col_r].round(0)
        resumo_mod["W/bpm"] = resumo_mod["W/bpm"].round(2)
        st.dataframe(resumo_mod, use_container_width=True, hide_index=True)


# ==============================================================================
# ABA 4: CONSULTA & HISTÓRICO
# ==============================================================================
with tab_query:
    q1, q2, q3 = st.columns([2, 2, 2])
    max_km_val = float(df_filt["distancia_km"].max()) if not df_filt.empty else 100.0
    max_km_lim = max(10.0, np.ceil(max_km_val))

    with q1:
        min_km = st.number_input("Distância mínima (km)", min_value=0.0, max_value=float(max_km_lim), value=0.0, step=5.0)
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
