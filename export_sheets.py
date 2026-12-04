import json
import os
import gspread
import numpy as np
import pandas as pd
import psycopg
from google.oauth2.service_account import Credentials


def get_env(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val:
        raise RuntimeError(f"Variável de ambiente obrigatória não definida: {name}")
    return val


def load_from_neon(database_url: str) -> pd.DataFrame:
    query = """
    SELECT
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

    df["distancia_km"] = (pd.to_numeric(df["distancia_m"], errors="coerce").fillna(0.0) / 1000.0).round(2)
    df["duracao_min"] = (pd.to_numeric(df["duracao_seg"], errors="coerce").fillna(0.0) / 60.0).round(0)
    df["duracao_h"] = pd.to_numeric(df["duracao_seg"], errors="coerce").fillna(0.0) / 3600.0
    df["elevacao_m"] = pd.to_numeric(df["ganho_elev_m"], errors="coerce").fillna(0.0).round(0)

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
    return df


def build_summary_rows(df: pd.DataFrame) -> list[list]:
    hoje_sp = pd.Timestamp.now(tz="America/Sao_Paulo").date()

    # Série diária de carga para CTL / ATL / TSB
    daily = df.groupby("data", as_index=False)["carga_efetiva"].sum().sort_values("data")
    full_idx = pd.date_range(start=daily["data"].min(), end=max(daily["data"].max(), hoje_sp), freq="D")
    s = daily.set_index(pd.to_datetime(daily["data"]))["carga_efetiva"].reindex(full_idx, fill_value=0.0)

    ctl = float(s.ewm(span=42, adjust=False).mean().iloc[-1])
    atl = float(s.ewm(span=7, adjust=False).mean().iloc[-1])
    tsb = float((s.ewm(span=42, adjust=False).mean().shift(1).fillna(0.0) - s.ewm(span=7, adjust=False).mean().shift(1).fillna(0.0)).iloc[-1])

    d7 = df[df["data"] >= (hoje_sp - pd.Timedelta(days=7))]
    d30 = df[df["data"] >= (hoje_sp - pd.Timedelta(days=30))]

    rows = [
        ["Indicador", "Valor", "Observacao"],
        ["Atualizado em (SP)", pd.Timestamp.now(tz="America/Sao_Paulo").strftime("%Y-%m-%d %H:%M"), "Sincronizacao automatica"],
        ["Total de sessoes no historico", int(len(df)), "Desde o inicio"],
        ["CTL (Carga Cronica ~42d)", round(ctl, 1), "Base aerobica / condicionamento acumulado"],
        ["ATL (Carga Aguda ~7d)", round(atl, 1), "Fadiga dos ultimos 7 dias"],
        ["TSB (Equilibrio / Prontidao)", round(tsb, 1), "Positivo = descansado; abaixo de -15 = fadiga alta"],
        ["Ultimos 7 dias - Sessoes", int(len(d7)), ""],
        ["Ultimos 7 dias - Distancia (km)", round(float(d7["distancia_km"].sum()), 1), ""],
        ["Ultimos 7 dias - Tempo (h)", round(float(d7["duracao_h"].sum()), 1), ""],
        ["Ultimos 7 dias - Elevacao (m)", round(float(d7["elevacao_m"].sum()), 0), ""],
        ["Ultimos 30 dias - Sessoes", int(len(d30)), ""],
        ["Ultimos 30 dias - Distancia (km)", round(float(d30["distancia_km"].sum()), 1), ""],
        ["Ultimos 30 dias - Tempo (h)", round(float(d30["duracao_h"].sum()), 1), ""],
        ["Ultimos 30 dias - Elevacao (m)", round(float(d30["elevacao_m"].sum()), 0), ""],
        ["Ultimos 30 dias - Potencia Media (W)", round(float(d30["potencia_media_w"].mean()), 0) if d30["potencia_media_w"].notna().any() else "", ""],
        ["Ultimos 30 dias - FC Media (bpm)", round(float(d30["fc_media"].mean()), 0) if d30["fc_media"].notna().any() else "", ""],
        ["Ultimos 30 dias - Eficiencia (W/bpm)", round(float(d30["eficiencia_w_bpm"].mean()), 2) if d30["eficiencia_w_bpm"].notna().any() else "", ""],
    ]
    return rows


def main() -> None:
    db_url = get_env("DATABASE_URL").strip('"').strip("'")
    sheet_id = get_env("GOOGLE_SHEET_ID")
    creds_raw = get_env("GOOGLE_CREDENTIALS_JSON")

    df = load_from_neon(db_url)
    if df.empty:
        print("Nenhuma sessão encontrada no Neon para exportar.")
        return

    creds_info = json.loads(creds_raw)
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    credentials = Credentials.from_service_account_info(creds_info, scopes=scopes)
    gc = gspread.authorize(credentials)
    sh = gc.open_by_key(sheet_id)

    # 1. Atualizar aba Resumo_Treinador
    summary_rows = build_summary_rows(df)
    try:
        ws_resumo = sh.worksheet("Resumo_Treinador")
    except gspread.WorksheetNotFound:
        ws_resumo = sh.add_worksheet(title="Resumo_Treinador", rows=50, cols=5)
    ws_resumo.clear()
    ws_resumo.update(summary_rows, value_input_option="USER_ENTERED")

    # 2. Atualizar aba Sessoes
    export_df = pd.DataFrame(
        {
            "Data_Hora_SP": df["data_hora_sp"].dt.strftime("%Y-%m-%d %H:%M"),
            "Data": df["data"].astype(str),
            "Modalidade": df["modalidade"].fillna(""),
            "Atividade": df["nome_atividade"].fillna(""),
            "Distancia_km": df["distancia_km"],
            "Duracao_min": df["duracao_min"],
            "Vel_Media_kmh": df["vel_media_kmh"],
            "Elevacao_m": df["elevacao_m"],
            "Potencia_Media_W": df["potencia_media_w"],
            "Potencia_NP_W": df["potencia_np_w"],
            "FC_Media_bpm": df["fc_media"],
            "FC_Max_bpm": df["fc_max"],
            "Cadencia_Media_rpm": df["cadencia_media_rpm"],
            "Eficiencia_W_bpm": df["eficiencia_w_bpm"],
            "Carga_Efetiva": df["carga_efetiva"],
        }
    )
    # Substituir NaN/None por string vazia para a API do Google Sheets aceitar sem erro
    export_df = export_df.replace({np.nan: ""})
    rows_sessoes = [export_df.columns.tolist()] + export_df.values.tolist()

    try:
        ws_sessoes = sh.worksheet("Sessoes")
    except gspread.WorksheetNotFound:
        ws_sessoes = sh.add_worksheet(title="Sessoes", rows=max(1000, len(rows_sessoes) + 50), cols=20)
    ws_sessoes.clear()
    ws_sessoes.update(rows_sessoes, value_input_option="USER_ENTERED")

    print(f"Google Sheets atualizado com sucesso: {len(export_df)} sessões exportadas.")


if __name__ == "__main__":
    main()
