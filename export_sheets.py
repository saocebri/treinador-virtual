import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import gspread
from google.oauth2.service_account import Credentials
import pandas as pd
import psycopg


SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]


def get_env(name: str, required: bool = True, default: str = "") -> str:
    val = os.getenv(name, "").strip()
    if not val:
        if required:
            raise RuntimeError(f"Variável de ambiente obrigatória não definida: {name}")
        return default
    return val.strip('"').strip("'")


def get_gspread_client(creds_json_str: str) -> gspread.Client:
    info = json.loads(creds_json_str)
    creds = Credentials.from_service_account_info(info, scopes=SCOPES)
    return gspread.authorize(creds)


def get_or_create_worksheet(
    sh: gspread.Spreadsheet, title: str, rows: int = 1000, cols: int = 30
) -> gspread.Worksheet:
    try:
        return sh.worksheet(title)
    except gspread.WorksheetNotFound:
        return sh.add_worksheet(title=title, rows=rows, cols=cols)


def df_to_sheet(ws: gspread.Worksheet, df: pd.DataFrame) -> None:
    ws.clear()
    if df.empty:
        ws.update(values=[["Sem registros disponíveis"]], range_name="A1")
        return

    clean_df = df.copy()
    for col in clean_df.columns:
        if pd.api.types.is_datetime64_any_dtype(clean_df[col]):
            clean_df[col] = clean_df[col].dt.strftime("%Y-%m-%d %H:%M")

    clean_df = clean_df.where(pd.notnull(clean_df), "")
    rows = [clean_df.columns.tolist()] + [
        [str(v) if isinstance(v, (datetime,)) else v for v in row]
        for row in clean_df.values.tolist()
    ]
    ws.update(values=rows, range_name="A1", value_input_option="USER_ENTERED")


def load_strava_sessions(conn: psycopg.Connection) -> pd.DataFrame:
    query = """
    SELECT
        id_externo,
        data_hora_inicio AT TIME ZONE 'America/Sao_Paulo' AS data_hora,
        modalidade,
        nome_treino,
        ROUND(duracao_seg / 60.0, 1) AS duracao_min,
        ROUND(distancia_m / 1000.0, 2) AS distancia_km,
        ganho_elev_m,
        potencia_media_w,
        potencia_np_w,
        fc_media,
        fc_max,
        cadencia_media_rpm,
        tss_estimado,
        ctl_pos_treino,
        atl_pos_treino,
        tsb_pos_treino
    FROM treinos_sessoes
    ORDER BY data_hora_inicio DESC
    LIMIT 300;
    """
    return pd.read_sql_query(query, conn)


def load_garmin_health(conn: psycopg.Connection) -> pd.DataFrame:
    query = """
    SELECT
        data::text AS data,
        sono_total_min,
        ROUND(sono_total_min / 60.0, 2) AS sono_horas,
        sono_profundo_min,
        sono_leve_min,
        sono_rem_min,
        sono_acordado_min,
        sono_score,
        training_readiness_score,
        training_readiness_nivel,
        hrv_ultima_noite_ms,
        hrv_media_ms,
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
        ROUND(distancia_dia_m / 1000.0, 2) AS distancia_dia_km,
        calorias_totais_kcal,
        calorias_ativas_kcal,
        minutos_intensidade_mod,
        minutos_intensidade_vig,
        vo2max_ciclismo,
        vo2max_corrida,
        peso_kg,
        gordura_corporal_pct,
        massa_muscular_kg,
        hidratacao_pct
    FROM garmin_saude_diaria
    ORDER BY data DESC
    LIMIT 120;
    """
    return pd.read_sql_query(query, conn)


def load_garmin_activities(conn: psycopg.Connection) -> pd.DataFrame:
    query = """
    SELECT
        id_garmin,
        data_hora_inicio AT TIME ZONE 'America/Sao_Paulo' AS data_hora,
        modalidade,
        nome_atividade,
        ROUND(duracao_seg / 60.0, 1) AS duracao_min,
        ROUND(distancia_m / 1000.0, 2) AS distancia_km,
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
    ORDER BY data_hora_inicio DESC
    LIMIT 200;
    """
    return pd.read_sql_query(query, conn)


def build_coach_summary(
    df_treinos: pd.DataFrame, df_saude: pd.DataFrame, df_garmin_ativ: pd.DataFrame
) -> pd.DataFrame:
    agora_brt = datetime.now(ZoneInfo("America/Sao_Paulo")).strftime("%Y-%m-%d %H:%M:%S")
    rows: list[list[object]] = [
        ["Atualizado_em_BRT", agora_brt, "Timestamp da última exportação automática"],
    ]

    # Métricas de Carga (Strava / PMC)
    if not df_treinos.empty:
        ultimo = df_treinos.iloc[0]
        rows.extend([
            ["CTL_Atual_Fitness", ultimo.get("ctl_pos_treino", ""), "Carga crônica (42 dias)"],
            ["ATL_Atual_Fadiga", ultimo.get("atl_pos_treino", ""), "Carga aguda (7 dias)"],
            ["TSB_Atual_Forma", ultimo.get("tsb_pos_treino", ""), "Balanço CTL - ATL"],
            ["Ultimo_Treino_Data", str(ultimo.get("data_hora", "")), str(ultimo.get("nome_treino", ""))],
            ["Ultimo_Treino_TSS", ultimo.get("tss_estimado", ""), f"{ultimo.get('distancia_km', 0)} km"],
        ])

        # Volume dos últimos 7 dias
        df_t = df_treinos.copy()
        df_t["dt"] = pd.to_datetime(df_t["data_hora"], errors="coerce")
        limite_7d = datetime.now() - timedelta(days=7)
        ult_7d = df_t[df_t["dt"] >= limite_7d]
        rows.extend([
            ["Sessoes_Ultimos_7d", int(len(ult_7d)), "Quantidade de treinos nos últimos 7 dias"],
            ["KM_Ultimos_7d", round(float(ult_7d["distancia_km"].fillna(0).sum()), 1), "Distância total 7 dias"],
            ["TSS_Ultimos_7d", round(float(ult_7d["tss_estimado"].fillna(0).sum()), 1), "Carga TSS acumulada 7 dias"],
        ])

    # Métricas de Recuperação & Saúde (Garmin Forerunner 965)
    if not df_saude.empty:
        # Pega o registro mais recente com sono ou readiness preenchido
        valid_saude = df_saude[
            df_saude["sono_total_min"].notnull() | df_saude["training_readiness_score"].notnull()
        ]
        if not valid_saude.empty:
            rec = valid_saude.iloc[0]
            rows.extend([
                ["Garmin_Ultima_Data", rec.get("data", ""), "Data mais recente com leitura consolidada"],
                ["Training_Readiness_Score", rec.get("training_readiness_score", ""), str(rec.get("training_readiness_nivel", ""))],
                ["Sono_Ultima_Noite_Min", rec.get("sono_total_min", ""), f"Score: {rec.get('sono_score', '')} | Profundo: {rec.get('sono_profundo_min', '')}m | REM: {rec.get('sono_rem_min', '')}m"],
                ["HRV_Ultima_Noite_ms", rec.get("hrv_ultima_noite_ms", ""), f"Média 7d: {rec.get('hrv_media_ms', '')} ms | Status: {rec.get('hrv_status', '')}"],
                ["Body_Battery_Max_Min", f"{rec.get('body_battery_max', '')} / {rec.get('body_battery_min', '')}", "Máxima e mínima do dia"],
                ["FC_Repouso_bpm", rec.get("fc_repouso_bpm", ""), f"Estresse médio: {rec.get('estresse_medio', '')}"],
            ])

        ult_7_saude = df_saude.head(7)
        vo2_series = df_saude["vo2max_ciclismo"].dropna()
        peso_series = df_saude["peso_kg"].dropna()
        rows.extend([
            ["Media_Sono_7d_Min", round(float(ult_7_saude["sono_total_min"].dropna().mean()), 1) if not ult_7_saude["sono_total_min"].dropna().empty else "", "Média de sono nos últimos 7 dias"],
            ["Media_HRV_7d_ms", round(float(ult_7_saude["hrv_ultima_noite_ms"].dropna().mean()), 1) if not ult_7_saude["hrv_ultima_noite_ms"].dropna().empty else "", "Média de HRV noturno nos últimos 7 dias"],
            ["Media_Readiness_7d", round(float(ult_7_saude["training_readiness_score"].dropna().mean()), 1) if not ult_7_saude["training_readiness_score"].dropna().empty else "", "Média de prontidão nos últimos 7 dias"],
            ["Media_FCRepouso_7d", round(float(ult_7_saude["fc_repouso_bpm"].dropna().mean()), 1) if not ult_7_saude["fc_repouso_bpm"].dropna().empty else "", "Média de FC repouso 7 dias"],
            ["VO2Max_Ciclismo_Atual", float(vo2_series.iloc[0]) if not vo2_series.empty else "", "Última estimativa de VO2 máx ciclismo Garmin"],
            ["Peso_Atual_Garmin_kg", float(peso_series.iloc[0]) if not peso_series.empty else "", "Último peso registrado no Garmin"],
        ])

    if not df_garmin_ativ.empty:
        ult_g = df_garmin_ativ.iloc[0]
        rows.extend([
            ["Garmin_Ultima_Atividade", str(ult_g.get("nome_atividade", "")), str(ult_g.get("data_hora", ""))],
            ["Garmin_Training_Load_Ult", ult_g.get("training_load_garmin", ""), f"Aeróbico: {ult_g.get('aerobic_training_effect', '')} | Anaeróbico: {ult_g.get('anaerobic_training_effect', '')}"],
        ])

    return pd.DataFrame(rows, columns=["Indicador", "Valor", "Observacao"])


def main() -> None:
    db_url = get_env("DATABASE_URL")
    sheet_id = get_env("GOOGLE_SHEET_ID")
    creds_json = get_env("GOOGLE_CREDENTIALS_JSON")

    with psycopg.connect(db_url) as conn:
        df_treinos = load_strava_sessions(conn)
        df_saude = load_garmin_health(conn)
        df_garmin_ativ = load_garmin_activities(conn)

    df_resumo = build_coach_summary(df_treinos, df_saude, df_garmin_ativ)

    gc = get_gspread_client(creds_json)
    sh = gc.open_by_key(sheet_id)

    ws_resumo = get_or_create_worksheet(sh, "Resumo_Treinador", rows=100, cols=10)
    ws_treinos = get_or_create_worksheet(sh, "Treinos_Strava", rows=500, cols=20)
    ws_saude = get_or_create_worksheet(sh, "Saude_Garmin", rows=200, cols=40)
    ws_garmin_ativ = get_or_create_worksheet(sh, "Atividades_Garmin", rows=300, cols=25)

    df_to_sheet(ws_resumo, df_resumo)
    df_to_sheet(ws_treinos, df_treinos)
    df_to_sheet(ws_saude, df_saude)
    df_to_sheet(ws_garmin_ativ, df_garmin_ativ)

    print(
        f"Exportação concluída: {len(df_treinos)} treinos Strava, "
        f"{len(df_saude)} dias saúde Garmin e {len(df_garmin_ativ)} atividades Garmin."
    )


if __name__ == "__main__":
    main()
