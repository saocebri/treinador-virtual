import os
import pandas as pd
import plotly.express as px
import psycopg
import streamlit as st

st.set_page_config(
    page_title="Treinador Virtual — Painel de Treinos",
    page_icon="🚴",
    layout="wide",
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

    # Eficiência aeróbica aproximada (W / bpm) quando houver potência e FC médias válidas
    mask_ef = (df["potencia_media_w"] > 0) & (df["fc_media"] > 0)
    df["eficiencia_w_bpm"] = pd.NA
    df.loc[mask_ef, "eficiencia_w_bpm"] = (
        df.loc[mask_ef, "potencia_media_w"] / df.loc[mask_ef, "fc_media"]
    ).round(2)

    return df


st.title("🚴 Treinador Virtual — Histórico & Carga")
st.caption("Dados sincronizados do Strava para o Neon PostgreSQL")

db_url = get_database_url()

col_top1, col_top2 = st.columns([6, 1])
with col_top2:
    if st.button("Atualizar dados", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

df = load_sessions(db_url)

if df.empty:
    st.warning("Nenhuma sessão encontrada na tabela `treinos_sessoes`.")
    st.stop()

# Filtros laterais
st.sidebar.header("Filtros")

janela = st.sidebar.selectbox(
    "Período",
    options=["Últimos 30 dias", "Últimos 90 dias", "Últimos 365 dias", "Todo o histórico"],
    index=1,
)

modalidades_disponiveis = sorted(df["modalidade"].dropna().unique().tolist())
modalidades_sel = st.sidebar.multiselect(
    "Modalidades",
    options=modalidades_disponiveis,
    default=modalidades_disponiveis,
)

df_filt = df.copy()
if modalidades_sel:
    df_filt = df_filt[df_filt["modalidade"].isin(modalidades_sel)]

hoje_sp = pd.Timestamp.now(tz="America/Sao_Paulo").date()
if janela == "Últimos 30 dias":
    df_filt = df_filt[df_filt["data"] >= (hoje_sp - pd.Timedelta(days=30))]
elif janela == "Últimos 90 dias":
    df_filt = df_filt[df_filt["data"] >= (hoje_sp - pd.Timedelta(days=90))]
elif janela == "Últimos 365 dias":
    df_filt = df_filt[df_filt["data"] >= (hoje_sp - pd.Timedelta(days=365))]

# KPIs principais
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Sessões", f"{len(df_filt)}")
k2.metric("Distância total", f"{df_filt['distancia_km'].sum():,.1f} km")
k3.metric("Tempo em movimento", f"{df_filt['duracao_h'].sum():,.1f} h")
k4.metric("Altimetria ganha", f"{df_filt['elevacao_m'].sum():,.0f} m")
pot_media = df_filt["potencia_media_w"].mean()
k5.metric("Potência média", f"{pot_media:.0f} W" if pd.notna(pot_media) else "—")

st.divider()

# Gráficos principais
g1, g2 = st.columns(2)

with g1:
    st.subheader("Distância semanal por modalidade (km)")
    if not df_filt.empty:
        sem_mod = (
            df_filt.groupby(["semana", "modalidade"], as_index=False)["distancia_km"]
            .sum()
            .sort_values("semana")
        )
        fig_sem = px.bar(
            sem_mod,
            x="semana",
            y="distancia_km",
            color="modalidade",
            labels={"semana": "Semana", "distancia_km": "Distância (km)", "modalidade": "Modalidade"},
        )
        st.plotly_chart(fig_sem, use_container_width=True)

with g2:
    st.subheader("Tempo semanal por modalidade (horas)")
    if not df_filt.empty:
        tempo_mod = (
            df_filt.groupby(["semana", "modalidade"], as_index=False)["duracao_h"]
            .sum()
            .sort_values("semana")
        )
        fig_tempo = px.bar(
            tempo_mod,
            x="semana",
            y="duracao_h",
            color="modalidade",
            labels={"semana": "Semana", "duracao_h": "Tempo (h)", "modalidade": "Modalidade"},
        )
        st.plotly_chart(fig_tempo, use_container_width=True)

g3, g4 = st.columns(2)

with g3:
    st.subheader("Altimetria semanal (m)")
    if not df_filt.empty:
        elev_sem = (
            df_filt.groupby("semana", as_index=False)["elevacao_m"]
            .sum()
            .sort_values("semana")
        )
        fig_elev = px.line(
            elev_sem,
            x="semana",
            y="elevacao_m",
            markers=True,
            labels={"semana": "Semana", "elevacao_m": "Elevação (m)"},
        )
        st.plotly_chart(fig_elev, use_container_width=True)

with g4:
    st.subheader("Potência média vs. FC média por sessão")
    df_pot = df_filt.dropna(subset=["potencia_media_w", "fc_media"])
    if not df_pot.empty:
        fig_pot = px.scatter(
            df_pot,
            x="fc_media",
            y="potencia_media_w",
            color="modalidade",
            hover_data=["data", "nome_atividade", "distancia_km"],
            labels={"fc_media": "FC Média (bpm)", "potencia_media_w": "Potência Média (W)"},
        )
        st.plotly_chart(fig_pot, use_container_width=True)
    else:
        st.info("Sem sessões com potência e FC médias preenchidas no filtro atual.")

st.divider()

# Tabela detalhada
st.subheader("Histórico de sessões")
colunas_exibir = [
    "data_hora_sp",
    "modalidade",
    "nome_atividade",
    "distancia_km",
    "duracao_h",
    "elevacao_m",
    "potencia_media_w",
    "potencia_np_w",
    "fc_media",
    "fc_max",
    "cadencia_media_rpm",
    "eficiencia_w_bpm",
    "carga_treino",
]
df_tabela = df_filt[colunas_exibir].copy()
df_tabela["data_hora_sp"] = df_tabela["data_hora_sp"].dt.strftime("%Y-%m-%d %H:%M")
df_tabela["distancia_km"] = df_tabela["distancia_km"].round(2)
df_tabela["duracao_h"] = df_tabela["duracao_h"].round(2)
df_tabela["elevacao_m"] = df_tabela["elevacao_m"].round(0)

st.dataframe(df_tabela, use_container_width=True, hide_index=True)
