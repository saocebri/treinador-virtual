import json
import os
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo
from garminconnect import Garmin
import psycopg


def get_env(name: str, required: bool = True, default: str = "") -> str:
    val = os.getenv(name, "").strip()
    if not val:
        if required:
            raise RuntimeError(f"Variável de ambiente obrigatória não definida: {name}")
        return default
    return val.strip('"').strip("'")


def init_garmin_client(email: str, password: str) -> Garmin:
    client = Garmin(email, password)
    tokenstore_json = os.getenv("GARMIN_TOKENSTORE_JSON", "").strip()
    if tokenstore_json:
        try:
            import tempfile
            with tempfile.TemporaryDirectory() as tmpdir:
                data = json.loads(tokenstore_json)
                for fname, content in data.items():
                    fpath = os.path.join(tmpdir, fname)
                    with open(fpath, "w", encoding="utf-8") as f:
                        f.write(content if isinstance(content, str) else json.dumps(content))
                client.login(tmpdir)
                return client
        except Exception as exc:
            print(f"Aviso: falha ao usar GARMIN_TOKENSTORE_JSON ({exc}), tentando login padrão.")
    client.login()
    return client


def safe_get(d: dict[str, Any] | None, *keys: str) -> Any:
    curr: Any = d
    for k in keys:
        if not isinstance(curr, dict):
            return None
        curr = curr.get(k)
    return curr


def sec_to_min(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(round(float(val) / 60.0))
    except (TypeError, ValueError):
        return None


def to_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


def to_float(val: Any, dec: int = 2, max_abs: float = 999999.99) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
        if abs(num) > max_abs:
            return None
        return round(num, dec)
    except (TypeError, ValueError):
        return None


def collect_day_health(client: Garmin, day_str: str) -> dict[str, Any]:
    raw_bundle: dict[str, Any] = {}

    def fetch(label: str, fn, *args) -> Any:
        try:
            res = fn(*args)
            raw_bundle[label] = res
            return res
        except Exception as exc:
            raw_bundle[label] = {"error": str(exc)}
            return None

    stats = fetch("stats", client.get_stats, day_str)
    sleep = fetch("sleep", client.get_sleep_data, day_str)
    hrv = fetch("hrv", client.get_hrv_data, day_str)
    stress = fetch("stress", client.get_stress_data, day_str)
    readiness = fetch("training_readiness", client.get_training_readiness, day_str)
    body_comp = fetch("body_composition", client.get_body_composition, day_str)
    max_metrics = fetch("max_metrics", client.get_max_metrics, day_str)

    sleep_dto = safe_get(sleep, "dailySleepDTO") or {}
    hrv_summary = safe_get(hrv, "hrvSummary") or {}

    tr_item: dict[str, Any] = {}
    if isinstance(readiness, list) and readiness:
        tr_item = readiness[0] if isinstance(readiness[0], dict) else {}
    elif isinstance(readiness, dict):
        tr_item = readiness

    vo2_bike = None
    vo2_run = None
    if isinstance(max_metrics, list):
        for item in max_metrics:
            if not isinstance(item, dict):
                continue
            generic = item.get("generic") or {}
            cycling = item.get("cycling") or {}
            if vo2_bike is None and cycling.get("vo2MaxPreciseValue") is not None:
                vo2_bike = to_float(cycling.get("vo2MaxPreciseValue"), 2)
            if vo2_run is None and generic.get("vo2MaxPreciseValue") is not None:
                vo2_run = to_float(generic.get("vo2MaxPreciseValue"), 2)

    comp_latest = {}
    if isinstance(body_comp, dict):
        metrics_list = safe_get(body_comp, "dateWeightList")
        if isinstance(metrics_list, list) and metrics_list:
            comp_latest = metrics_list[0] if isinstance(metrics_list[0], dict) else {}

    peso_g = safe_get(stats, "weight")
    peso_kg = to_float(float(peso_g) / 1000.0, 2) if peso_g else to_float(comp_latest.get("weight"), 2)

    return {
        "data": date.fromisoformat(day_str),
        "sono_total_min": sec_to_min(sleep_dto.get("sleepTimeSeconds")),
        "sono_profundo_min": sec_to_min(sleep_dto.get("deepSleepSeconds")),
        "sono_leve_min": sec_to_min(sleep_dto.get("lightSleepSeconds")),
        "sono_rem_min": sec_to_min(sleep_dto.get("remSleepSeconds")),
        "sono_acordado_min": sec_to_min(sleep_dto.get("awakeSleepSeconds")),
        "sono_score": to_int(safe_get(sleep_dto, "sleepScores", "overall", "value") or sleep_dto.get("sleepScore")),
        "training_readiness_score": to_int(tr_item.get("score")),
        "training_readiness_nivel": tr_item.get("level") or tr_item.get("inputContext"),
        "hrv_media_ms": to_float(hrv_summary.get("weeklyAvg"), 2),
        "hrv_ultima_noite_ms": to_float(hrv_summary.get("lastNightAvg"), 2),
        "hrv_status": hrv_summary.get("status"),
        "body_battery_max": to_int(safe_get(stats, "bodyBatteryHighestValue")),
        "body_battery_min": to_int(safe_get(stats, "bodyBatteryLowestValue")),
        "body_battery_carregado": to_int(safe_get(stats, "bodyBatteryChargedValue")),
        "body_battery_drenado": to_int(safe_get(stats, "bodyBatteryDrainedValue")),
        "estresse_medio": to_int(safe_get(stats, "averageStressLevel")),
        "estresse_max": to_int(safe_get(stats, "maxStressLevel")),
        "fc_repouso_bpm": to_int(safe_get(stats, "restingHeartRate")),
        "fc_min_dia_bpm": to_int(safe_get(stats, "minHeartRate")),
        "fc_max_dia_bpm": to_int(safe_get(stats, "maxHeartRate")),
        "spo2_medio": to_float(safe_get(stats, "averageSpo2"), 2),
        "respiracao_sono_rpm": to_float(sleep_dto.get("averageRespirationValue"), 2),
        "passos": to_int(safe_get(stats, "totalSteps")),
        "distancia_dia_m": to_float(safe_get(stats, "totalDistanceMeters"), 2),
        "calorias_totais_kcal": to_int(safe_get(stats, "totalKilocalories")),
        "calorias_ativas_kcal": to_int(safe_get(stats, "activeKilocalories")),
        "minutos_intensidade_mod": to_int(safe_get(stats, "moderateIntensityMinutes")),
        "minutos_intensidade_vig": to_int(safe_get(stats, "vigorousIntensityMinutes")),
        "vo2max_ciclismo": vo2_bike,
        "vo2max_corrida": vo2_run,
        "training_status": None,
        "peso_kg": peso_kg,
        "gordura_corporal_pct": to_float(comp_latest.get("bodyFatPercentage"), 2),
        "massa_muscular_kg": to_float(comp_latest.get("muscleMass"), 2),
        "hidratacao_pct": to_float(comp_latest.get("hydrationPercentage"), 2),
        "dados_brutos": json.dumps(raw_bundle, default=str),
    }


def upsert_health_day(conn: psycopg.Connection, row: dict[str, Any]) -> None:
    sql = """
    INSERT INTO garmin_saude_diaria (
        data, sono_total_min, sono_profundo_min, sono_leve_min, sono_rem_min, sono_acordado_min,
        sono_score, training_readiness_score, training_readiness_nivel, hrv_media_ms,
        hrv_ultima_noite_ms, hrv_status, body_battery_max, body_battery_min,
        body_battery_carregado, body_battery_drenado, estresse_medio, estresse_max,
        fc_repouso_bpm, fc_min_dia_bpm, fc_max_dia_bpm, spo2_medio, respiracao_sono_rpm,
        passos, distancia_dia_m, calorias_totais_kcal, calorias_ativas_kcal,
        minutos_intensidade_mod, minutos_intensidade_vig, vo2max_ciclismo, vo2max_corrida,
        training_status, peso_kg, gordura_corporal_pct, massa_muscular_kg, hidratacao_pct,
        dados_brutos, atualizado_em
    ) VALUES (
        %(data)s, %(sono_total_min)s, %(sono_profundo_min)s, %(sono_leve_min)s, %(sono_rem_min)s, %(sono_acordado_min)s,
        %(sono_score)s, %(training_readiness_score)s, %(training_readiness_nivel)s, %(hrv_media_ms)s,
        %(hrv_ultima_noite_ms)s, %(hrv_status)s, %(body_battery_max)s, %(body_battery_min)s,
        %(body_battery_carregado)s, %(body_battery_drenado)s, %(estresse_medio)s, %(estresse_max)s,
        %(fc_repouso_bpm)s, %(fc_min_dia_bpm)s, %(fc_max_dia_bpm)s, %(spo2_medio)s, %(respiracao_sono_rpm)s,
        %(passos)s, %(distancia_dia_m)s, %(calorias_totais_kcal)s, %(calorias_ativas_kcal)s,
        %(minutos_intensidade_mod)s, %(minutos_intensidade_vig)s, %(vo2max_ciclismo)s, %(vo2max_corrida)s,
        %(training_status)s, %(peso_kg)s, %(gordura_corporal_pct)s, %(massa_muscular_kg)s, %(hidratacao_pct)s,
        %(dados_brutos)s::jsonb, NOW()
    )
    ON CONFLICT (data) DO UPDATE SET
        sono_total_min = COALESCE(EXCLUDED.sono_total_min, garmin_saude_diaria.sono_total_min),
        sono_profundo_min = COALESCE(EXCLUDED.sono_profundo_min, garmin_saude_diaria.sono_profundo_min),
        sono_leve_min = COALESCE(EXCLUDED.sono_leve_min, garmin_saude_diaria.sono_leve_min),
        sono_rem_min = COALESCE(EXCLUDED.sono_rem_min, garmin_saude_diaria.sono_rem_min),
        sono_acordado_min = COALESCE(EXCLUDED.sono_acordado_min, garmin_saude_diaria.sono_acordado_min),
        sono_score = COALESCE(EXCLUDED.sono_score, garmin_saude_diaria.sono_score),
        training_readiness_score = COALESCE(EXCLUDED.training_readiness_score, garmin_saude_diaria.training_readiness_score),
        training_readiness_nivel = COALESCE(EXCLUDED.training_readiness_nivel, garmin_saude_diaria.training_readiness_nivel),
        hrv_media_ms = COALESCE(EXCLUDED.hrv_media_ms, garmin_saude_diaria.hrv_media_ms),
        hrv_ultima_noite_ms = COALESCE(EXCLUDED.hrv_ultima_noite_ms, garmin_saude_diaria.hrv_ultima_noite_ms),
        hrv_status = COALESCE(EXCLUDED.hrv_status, garmin_saude_diaria.hrv_status),
        body_battery_max = COALESCE(EXCLUDED.body_battery_max, garmin_saude_diaria.body_battery_max),
        body_battery_min = COALESCE(EXCLUDED.body_battery_min, garmin_saude_diaria.body_battery_min),
        body_battery_carregado = COALESCE(EXCLUDED.body_battery_carregado, garmin_saude_diaria.body_battery_carregado),
        body_battery_drenado = COALESCE(EXCLUDED.body_battery_drenado, garmin_saude_diaria.body_battery_drenado),
        estresse_medio = COALESCE(EXCLUDED.estresse_medio, garmin_saude_diaria.estresse_medio),
        estresse_max = COALESCE(EXCLUDED.estresse_max, garmin_saude_diaria.estresse_max),
        fc_repouso_bpm = COALESCE(EXCLUDED.fc_repouso_bpm, garmin_saude_diaria.fc_repouso_bpm),
        fc_min_dia_bpm = COALESCE(EXCLUDED.fc_min_dia_bpm, garmin_saude_diaria.fc_min_dia_bpm),
        fc_max_dia_bpm = COALESCE(EXCLUDED.fc_max_dia_bpm, garmin_saude_diaria.fc_max_dia_bpm),
        spo2_medio = COALESCE(EXCLUDED.spo2_medio, garmin_saude_diaria.spo2_medio),
        respiracao_sono_rpm = COALESCE(EXCLUDED.respiracao_sono_rpm, garmin_saude_diaria.respiracao_sono_rpm),
        passos = COALESCE(EXCLUDED.passos, garmin_saude_diaria.passos),
        distancia_dia_m = COALESCE(EXCLUDED.distancia_dia_m, garmin_saude_diaria.distancia_dia_m),
        calorias_totais_kcal = COALESCE(EXCLUDED.calorias_totais_kcal, garmin_saude_diaria.calorias_totais_kcal),
        calorias_ativas_kcal = COALESCE(EXCLUDED.calorias_ativas_kcal, garmin_saude_diaria.calorias_ativas_kcal),
        minutos_intensidade_mod = COALESCE(EXCLUDED.minutos_intensidade_mod, garmin_saude_diaria.minutos_intensidade_mod),
        minutos_intensidade_vig = COALESCE(EXCLUDED.minutos_intensidade_vig, garmin_saude_diaria.minutos_intensidade_vig),
        vo2max_ciclismo = COALESCE(EXCLUDED.vo2max_ciclismo, garmin_saude_diaria.vo2max_ciclismo),
        vo2max_corrida = COALESCE(EXCLUDED.vo2max_corrida, garmin_saude_diaria.vo2max_corrida),
        peso_kg = COALESCE(EXCLUDED.peso_kg, garmin_saude_diaria.peso_kg),
        gordura_corporal_pct = COALESCE(EXCLUDED.gordura_corporal_pct, garmin_saude_diaria.gordura_corporal_pct),
        massa_muscular_kg = COALESCE(EXCLUDED.massa_muscular_kg, garmin_saude_diaria.massa_muscular_kg),
        hidratacao_pct = COALESCE(EXCLUDED.hidratacao_pct, garmin_saude_diaria.hidratacao_pct),
        dados_brutos = EXCLUDED.dados_brutos,
        atualizado_em = NOW();
    """
    with conn.cursor() as cur:
        cur.execute(sql, row)


def upsert_activity(conn: psycopg.Connection, act: dict[str, Any]) -> None:
    act_id = str(act.get("activityId"))
    start_str = act.get("startTimeGMT") or act.get("startTimeLocal")
    dt_inicio = datetime.fromisoformat(start_str.replace("Z", "+00:00"))
    if dt_inicio.tzinfo is None:
        dt_inicio = dt_inicio.replace(tzinfo=timezone.utc)

    mod = safe_get(act, "activityType", "typeKey") or "outro"
    nome = act.get("activityName") or "Atividade Garmin"

    row = {
        "id_garmin": act_id,
        "data_hora_inicio": dt_inicio,
        "modalidade": str(mod),
        "nome_atividade": str(nome),
        "duracao_seg": to_int(act.get("duration")),
        "tempo_movimento_seg": to_int(act.get("elapsedDuration")),
        "distancia_m": to_float(act.get("distance"), 2),
        "ganho_elev_m": to_float(act.get("elevationGain"), 2),
        "perda_elev_m": to_float(act.get("elevationLoss"), 2),
        "fc_media": to_int(act.get("averageHR")),
        "fc_max": to_int(act.get("maxHR")),
        "potencia_media_w": to_float(act.get("avgPower"), 2),
        "potencia_np_w": to_float(act.get("normPower"), 2),
        "potencia_max_w": to_float(act.get("maxPower"), 2),
        "cadencia_media_rpm": to_float(act.get("averageBikingCadenceInRevPerMinute") or act.get("averageCadence"), 2),
        "cadencia_max_rpm": to_float(act.get("maxBikingCadenceInRevPerMinute") or act.get("maxCadence"), 2),
        "calorias_kcal": to_int(act.get("calories")),
        "training_load_garmin": to_float(act.get("activityTrainingLoad"), 2),
        "aerobic_training_effect": to_float(act.get("aerobicTrainingEffect"), 2),
        "anaerobic_training_effect": to_float(act.get("anaerobicTrainingEffect"), 2),
        "vo2max_estimado": to_float(act.get("vO2MaxValue"), 2),
        "tempo_recuperacao_horas": to_float((act.get("recoveryTime") or 0) / 3600.0 if act.get("recoveryTime") else None, 1),
        "temp_media_c": to_float(act.get("avgTemperature"), 2),
        "dados_brutos": json.dumps(act, default=str),
    }

    sql = """
    INSERT INTO garmin_atividades (
        id_garmin, data_hora_inicio, modalidade, nome_atividade, duracao_seg, tempo_movimento_seg,
        distancia_m, ganho_elev_m, perda_elev_m, fc_media, fc_max, potencia_media_w,
        potencia_np_w, potencia_max_w, cadencia_media_rpm, cadencia_max_rpm, calorias_kcal,
        training_load_garmin, aerobic_training_effect, anaerobic_training_effect,
        vo2max_estimado, tempo_recuperacao_horas, temp_media_c, dados_brutos, atualizado_em
    ) VALUES (
        %(id_garmin)s, %(data_hora_inicio)s, %(modalidade)s, %(nome_atividade)s, %(duracao_seg)s, %(tempo_movimento_seg)s,
        %(distancia_m)s, %(ganho_elev_m)s, %(perda_elev_m)s, %(fc_media)s, %(fc_max)s, %(potencia_media_w)s,
        %(potencia_np_w)s, %(potencia_max_w)s, %(cadencia_media_rpm)s, %(cadencia_max_rpm)s, %(calorias_kcal)s,
        %(training_load_garmin)s, %(aerobic_training_effect)s, %(anaerobic_training_effect)s,
        %(vo2max_estimado)s, %(tempo_recuperacao_horas)s, %(temp_media_c)s, %(dados_brutos)s::jsonb, NOW()
    )
    ON CONFLICT (id_garmin) DO UPDATE SET
        data_hora_inicio = EXCLUDED.data_hora_inicio,
        modalidade = EXCLUDED.modalidade,
        nome_atividade = EXCLUDED.nome_atividade,
        duracao_seg = COALESCE(EXCLUDED.duracao_seg, garmin_atividades.duracao_seg),
        tempo_movimento_seg = COALESCE(EXCLUDED.tempo_movimento_seg, garmin_atividades.tempo_movimento_seg),
        distancia_m = COALESCE(EXCLUDED.distancia_m, garmin_atividades.distancia_m),
        ganho_elev_m = COALESCE(EXCLUDED.ganho_elev_m, garmin_atividades.ganho_elev_m),
        perda_elev_m = COALESCE(EXCLUDED.perda_elev_m, garmin_atividades.perda_elev_m),
        fc_media = COALESCE(EXCLUDED.fc_media, garmin_atividades.fc_media),
        fc_max = COALESCE(EXCLUDED.fc_max, garmin_atividades.fc_max),
        potencia_media_w = COALESCE(EXCLUDED.potencia_media_w, garmin_atividades.potencia_media_w),
        potencia_np_w = COALESCE(EXCLUDED.potencia_np_w, garmin_atividades.potencia_np_w),
        potencia_max_w = COALESCE(EXCLUDED.potencia_max_w, garmin_atividades.potencia_max_w),
        cadencia_media_rpm = COALESCE(EXCLUDED.cadencia_media_rpm, garmin_atividades.cadencia_media_rpm),
        cadencia_max_rpm = COALESCE(EXCLUDED.cadencia_max_rpm, garmin_atividades.cadencia_max_rpm),
        calorias_kcal = COALESCE(EXCLUDED.calorias_kcal, garmin_atividades.calorias_kcal),
        training_load_garmin = COALESCE(EXCLUDED.training_load_garmin, garmin_atividades.training_load_garmin),
        aerobic_training_effect = COALESCE(EXCLUDED.aerobic_training_effect, garmin_atividades.aerobic_training_effect),
        anaerobic_training_effect = COALESCE(EXCLUDED.anaerobic_training_effect, garmin_atividades.anaerobic_training_effect),
        vo2max_estimado = COALESCE(EXCLUDED.vo2max_estimado, garmin_atividades.vo2max_estimado),
        tempo_recuperacao_horas = COALESCE(EXCLUDED.tempo_recuperacao_horas, garmin_atividades.tempo_recuperacao_horas),
        temp_media_c = COALESCE(EXCLUDED.temp_media_c, garmin_atividades.temp_media_c),
        dados_brutos = EXCLUDED.dados_brutos,
        atualizado_em = NOW();
    """
    with conn.cursor() as cur:
        cur.execute(sql, row)


def main() -> None:
    db_url = get_env("DATABASE_URL")
    email = get_env("GARMIN_EMAIL")
    password = get_env("GARMIN_PASSWORD")
    days = int(get_env("GARMIN_DAYS", required=False, default="7"))

    client = init_garmin_client(email, password)
    hoje = datetime.now(ZoneInfo("America/Sao_Paulo")).date()
    data_ini = hoje - timedelta(days=max(1, days) - 1)
    total_dias = (hoje - data_ini).days + 1

    with psycopg.connect(db_url) as conn:
        for offset in range(total_dias):
            d_str = (data_ini + timedelta(days=offset)).isoformat()
            health_row = collect_day_health(client, d_str)
            upsert_health_day(conn, health_row)
            if total_dias > 10:
                time.sleep(0.25)
                if (offset + 1) % 15 == 0:
                    conn.commit()
                    print(f"Progresso saúde Garmin: {offset + 1}/{total_dias} dias...")

        activities = client.get_activities_by_date(data_ini.isoformat(), hoje.isoformat())
        if isinstance(activities, list):
            for act in activities:
                if isinstance(act, dict) and act.get("activityId") is not None:
                    upsert_activity(conn, act)

        conn.commit()
        print(f"Garmin sincronizado de {data_ini} até {hoje} ({len(activities) if isinstance(activities, list) else 0} atividades).")


if __name__ == "__main__":
    main()
