def load_strava_sessions(conn: psycopg.Connection) -> pd.DataFrame:
    query = """
    SELECT
        id_externo,
        data_hora_inicio AT TIME ZONE 'America/Sao_Paulo' AS data_hora,
        modalidade,
        nome_atividade,
        ROUND(COALESCE(duracao_seg, 0) / 60.0, 1) AS duracao_min,
        ROUND(COALESCE(distancia_m, 0) / 1000.0, 2) AS distancia_km,
        ganho_elev_m,
        potencia_media_w,
        potencia_np_w,
        fc_media,
        fc_max,
        cadencia_media_rpm,
        carga_treino
    FROM treinos_sessoes
    ORDER BY data_hora_inicio DESC
    LIMIT 300;
    """
    return pd.read_sql_query(query, conn)


def build_coach_summary(
    df_treinos: pd.DataFrame, df_saude: pd.DataFrame, df_garmin_ativ: pd.DataFrame
) -> pd.DataFrame:
    agora_brt = datetime.now(ZoneInfo("America/Sao_Paulo")).strftime("%Y-%m-%d %H:%M:%S")
    rows: list[list[object]] = [
        ["Atualizado_em_BRT", agora_brt, "Timestamp da última exportação automática"],
    ]

    if not df_treinos.empty:
        df_t = df_treinos.copy()
        df_t["dt"] = pd.to_datetime(df_t["data_hora"], errors="coerce")
        df_t["carga_efetiva"] = pd.to_numeric(df_t["carga_treino"], errors="coerce").fillna(
            (pd.to_numeric(df_t["duracao_min"], errors="coerce").fillna(0.0) / 60.0) * 50.0
        )

        # Calcula CTL / ATL / TSB diários a partir da carga efetiva
        daily = (
            df_t.dropna(subset=["dt"])
            .assign(dia=lambda x: x["dt"].dt.date)
            .groupby("dia", as_index=False)["carga_efetiva"]
            .sum()
            .sort_values("dia")
        )
        if not daily.empty:
            idx = pd.date_range(start=daily["dia"].min(), end=daily["dia"].max(), freq="D")
            s = daily.set_index(pd.to_datetime(daily["dia"]))["carga_efetiva"].reindex(idx, fill_value=0.0)
            ctl = s.ewm(span=42, adjust=False).mean().iloc[-1]
            atl = s.ewm(span=7, adjust=False).mean().iloc[-1]
            tsb = ctl - atl
            rows.extend([
                ["CTL_Atual_Fitness", round(float(ctl), 1), "Carga crônica (~42 dias)"],
                ["ATL_Atual_Fadiga", round(float(atl), 1), "Carga aguda (~7 dias)"],
                ["TSB_Atual_Forma", round(float(tsb), 1), "Balanço CTL - ATL"],
            ])

        ultimo = df_t.iloc[0]
        limite_7d = datetime.now() - timedelta(days=7)
        ult_7d = df_t[df_t["dt"] >= limite_7d]

        rows.extend([
            ["Ultimo_Treino_Data", str(ultimo.get("data_hora", "")), str(ultimo.get("nome_atividade", ""))],
            ["Ultimo_Treino_Carga", round(float(ultimo.get("carga_efetiva", 0) or 0), 1), f"{ultimo.get('distancia_km', 0)} km"],
            ["Sessoes_Ultimos_7d", int(len(ult_7d)), "Quantidade de treinos nos últimos 7 dias"],
            ["KM_Ultimos_7d", round(float(pd.to_numeric(ult_7d["distancia_km"], errors="coerce").fillna(0).sum()), 1), "Distância total 7 dias"],
            ["Carga_Ultimos_7d", round(float(ult_7d["carga_efetiva"].sum()), 1), "Carga acumulada 7 dias"],
        ])

    if not df_saude.empty:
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
