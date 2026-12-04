import os
from datetime import datetime, timedelta, timezone
import psycopg
import requests


def get_env(name: str, required: bool = True) -> str:
    val = os.getenv(name)
    if val is not None:
        val = val.strip().strip('"').strip("'")
    if required and not val:
        raise RuntimeError(f"Variável de ambiente obrigatória não definida: {name}")
    return val or ""


def refresh_strava_token(client_id: str, client_secret: str, refresh_token: str) -> str:
    resp = requests.post(
        "https://www.strava.com/oauth/token",
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def fetch_activities(access_token: str, days_back: int | None = 30) -> list[dict]:
    headers = {"Authorization": f"Bearer {access_token}"}
    activities: list[dict] = []
    page = 1

    while True:
        params: dict[str, int] = {"per_page": 200, "page": page}
        if days_back is not None:
            params["after"] = int(
                (datetime.now(timezone.utc) - timedelta(days=days_back)).timestamp()
            )

        resp = requests.get(
            "https://www.strava.com/api/v3/athlete/activities",
            headers=headers,
            params=params,
            timeout=30,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        activities.extend(batch)
        page += 1

    return activities


def map_modalidade(sport_type: str | None, act_type: str | None) -> str:
    raw = (sport_type or act_type or "outro").lower()
    mapping = {
        "roadride": "road",
        "gravelride": "gravel",
        "mountainbikeride": "mtb",
        "virtualride": "virtual_bike",
        "ride": "bike",
        "workout": "gym",
        "weighttraining": "gym",
        "run": "run",
        "trailrun": "trail_run",
        "walk": "walk",
        "hike": "hike",
    }
    return mapping.get(raw, raw)


def upsert_activities(database_url: str, activities: list[dict]) -> int:
    sql = """
    INSERT INTO treinos_sessoes (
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
    )
    VALUES (
        %(origem)s,
        %(id_externo)s,
        %(data_hora_inicio)s,
        %(modalidade)s,
        %(nome_atividade)s,
        %(duracao_seg)s,
        %(distancia_m)s,
        %(ganho_elev_m)s,
        %(fc_media)s,
        %(fc_max)s,
        %(potencia_media_w)s,
        %(potencia_np_w)s,
        %(cadencia_media_rpm)s,
        %(calorias_kcal)s,
        %(carga_treino)s
    )
    ON CONFLICT (id_externo) DO UPDATE SET
        data_hora_inicio   = EXCLUDED.data_hora_inicio,
        modalidade         = EXCLUDED.modalidade,
        nome_atividade     = EXCLUDED.nome_atividade,
        duracao_seg        = EXCLUDED.duracao_seg,
        distancia_m        = EXCLUDED.distancia_m,
        ganho_elev_m       = EXCLUDED.ganho_elev_m,
        fc_media           = EXCLUDED.fc_media,
        fc_max             = EXCLUDED.fc_max,
        potencia_media_w   = EXCLUDED.potencia_media_w,
        potencia_np_w      = EXCLUDED.potencia_np_w,
        cadencia_media_rpm = EXCLUDED.cadencia_media_rpm,
        calorias_kcal      = EXCLUDED.calorias_kcal,
        carga_treino       = EXCLUDED.carga_treino;
    """

    count = 0
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            for act in activities:
                row = {
                    "origem": "strava",
                    "id_externo": str(act["id"]),
                    "data_hora_inicio": act.get("start_date"),
                    "modalidade": map_modalidade(act.get("sport_type"), act.get("type")),
                    "nome_atividade": act.get("name"),
                    "duracao_seg": int(act.get("moving_time") or act.get("elapsed_time") or 0),
                    "distancia_m": act.get("distance"),
                    "ganho_elev_m": act.get("total_elevation_gain"),
                    "fc_media": act.get("average_heartrate"),
                    "fc_max": act.get("max_heartrate"),
                    "potencia_media_w": act.get("average_watts"),
                    "potencia_np_w": act.get("weighted_average_watts"),
                    "cadencia_media_rpm": act.get("average_cadence"),
                    "calorias_kcal": act.get("kilojoules"),
                    "carga_treino": act.get("suffer_score"),
                }
                cur.execute(sql, row)
                count += 1
        conn.commit()
    return count


def main() -> None:
    database_url = get_env("DATABASE_URL")
    client_id = get_env("STRAVA_CLIENT_ID")
    client_secret = get_env("STRAVA_CLIENT_SECRET")
    refresh_token = get_env("STRAVA_REFRESH_TOKEN")
    sync_all = get_env("SYNC_ALL_HISTORY", required=False).lower() == "true"

    access_token = refresh_strava_token(client_id, client_secret, refresh_token)
    days_back = None if sync_all else 30
    activities = fetch_activities(access_token, days_back=days_back)
    saved = upsert_activities(database_url, activities)
    modo = "HISTÓRICO COMPLETO" if sync_all else "ÚLTIMOS 30 DIAS"
    print(
        f"Sincronização [{modo}] concluída: {len(activities)} atividades lidas, "
        f"{saved} processadas no Neon."
    )


if __name__ == "__main__":
    main()
