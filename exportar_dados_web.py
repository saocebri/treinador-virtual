"""
exportar_dados_web.py
Exporta 100% do histórico do banco Neon PostgreSQL (treinos_sessoes,
garmin_atividades, garmin_saude_diaria, composicao_corporal) para docs/dados.json.

Uso:
  DATABASE_URL="postgresql://..." python exportar_dados_web.py
"""

import json
import os
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

OUTPUT_PATH = Path("docs/dados.json")
FTP_PADRAO = 210
FC_MAX = 197
FC_REPOUSO = 54


def get_db_connection(db_url: str):
    try:
        import psycopg
        from psycopg.rows import dict_row
        return "psycopg", psycopg.connect(db_url, row_factory=dict_row)
    except ImportError:
        import psycopg2
        import psycopg2.extras
        return "psycopg2", psycopg2.connect(db_url, cursor_factory=psycopg2.extras.RealDictCursor)


def to_float(v):
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, Decimal):
        return float(v)
    try:
        return float(str(v).replace(",", "."))
    except ValueError:
        return None


def fmt_dt(v):
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M")
    if isinstance(v, date):
        return v.strftime("%Y-%m-%d")
    return str(v)[:16].replace("T", " ")


def fmt_date(v):
    s = fmt_dt(v)
    return s[:10] if s else None


def fetch_all_safe(conn, sql: str):
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
            if not rows:
                return []
            if isinstance(rows[0], dict):
                return [dict(r) for r in rows]
            cols = [desc[0] for desc in cur.description]
            return [dict(zip(cols, r)) for r in rows]
    except Exception as exc:
        print(f"[AVISO] Erro na query: {exc}")
        try:
            conn.rollback()
        except Exception:
            pass
        return []


def normalizar_modalidade(mod, nome="", dist_km=0.0, elev_m=0.0):
    m = (mod or "").lower()
    n = (nome or "").lower()
    if any(k in m for k in ("indoor", "virtual")) or any(k in n for k in ("mywhoosh", "indoor", "rolo", "zwift")):
        return "indoor"
    if "ebike" in m or "emountain" in m or "electric" in m:
        return "ebike"
    if "mtb" in m or "mountain" in m or "#mtb" in n or any(k in n for k in ("trilha", "serra", "vale europeu", "caminho")):
        return "mtb"
    if "gravel" in m or "cyclocross" in m or "#grv" in n or "estrada" in n:
        return "gravel"
    if any(k in m for k in ("strength", "weight", "gym", "workout")) or "muscula" in n:
        return "forca"
    if "run" in m or "walk" in m or "caminhada" in n:
        return "corrida"
    if any(k in m for k in ("ride", "bike", "cycling", "road")) or "#spd" in n or any(k in n for k in ("pedal", "giro", "volta", "ciclismo")):
        return "road"
    # Se veio genérico/vazio mas tem distância de pedal e elevação relevante, trata como gravel/mtb
    if (dist_km or 0) >= 3.0 and (elev_m or 0) >= 80:
        return "mtb" if (elev_m or 0) / max(dist_km or 1, 1) >= 15 else "gravel"
    return "outro"




def construir_historico_pesos(rows_comp, rows_saude):
    """Combina medições de peso da Relaxmedic e do Garmin ordenadas por data crescente."""
    por_data = {}
    for r in rows_saude:
        d = fmt_date(r.get("data"))
        p = to_float(r.get("peso_kg"))
        if d and p and 45 <= p <= 160:
            por_data[d] = p
    for r in rows_comp:
        d = fmt_date(r.get("data_hora"))
        p = to_float(r.get("peso_kg"))
        if d and p and 45 <= p <= 160:
            por_data[d] = p  # Relaxmedic tem prioridade na mesma data
    return sorted(por_data.items(), key=lambda x: x[0])


def obter_peso_na_data(data_str, historico_pesos, fallback_kg=87.0):
    """Retorna o peso mais recente até a data do treino (ou o mais antigo se anterior à 1ª pesagem)."""
    if not historico_pesos:
        return fallback_kg
    if not data_str:
        return historico_pesos[-1][1]
    peso_escolhido = historico_pesos[0][1]
    for d, p in historico_pesos:
        if d <= data_str:
            peso_escolhido = p
        else:
            break
    return peso_escolhido


def estimar_potencia_fisica(modalidade, dur_min, dist_km, elev_m, peso_atleta_kg=87.0, te_aer=None, te_ana=None):
    """
    Estima potência média mecânica (W) pela física do ciclismo (gravidade + rolamento + aero),
    refinando com o Training Effect quando disponível e evitando estimar treinos de força/corrida.
    """
    if modalidade in ("forca", "corrida"):
        return None
    if not dur_min or dur_min <= 2 or not dist_km or dist_km <= 0.3:
        return None

    dur_s = dur_min * 60.0
    dist_m = dist_km * 1000.0
    v = dist_m / dur_s  # m/s
    if v < 1.2 or v > 18.0:  # fora de faixa plausível de pedal (4.3 a 65 km/h)
        return None

    # Parâmetros por modalidade (peso_bike_kg, crr, cda)
    perfis = {
        "road": (9.5, 0.0050, 0.36),
        "gravel": (10.8, 0.0075, 0.40),
        "mtb": (12.8, 0.0115, 0.45),
        "ebike": (21.5, 0.0105, 0.44),
        "outro": (11.5, 0.0095, 0.42),
    }
    peso_bike, crr, cda = perfis.get(modalidade, (11.5, 0.0095, 0.42))
    massa_total = (peso_atleta_kg or 87.0) + peso_bike
    g = 9.80665
    rho = 1.18  # densidade do ar média (~700-850m altitude SP/MG)

    elev = max(0.0, elev_m or 0.0)
    # Potência gravitacional líquida (subidas exigem trabalho extra; descidas não devolvem 100% pelo freio/aero)
    p_grav = (massa_total * g * elev) / dur_s
    # Potência de rolamento
    p_roll = crr * massa_total * g * v
    # Potência aerodinâmica
    p_aero = 0.5 * rho * cda * (v ** 3)

    # Eficiência de transmissão (~97%)
    p_total = (p_grav + p_roll + p_aero) / 0.97

    # Na e-bike o motor auxilia parte da potência mecânica
    if modalidade == "ebike":
        p_total *= 0.58

    # Ajuste leve pelo Training Effect quando presente (ex.: TE aeróbico >= 3.5 indica maior esforço relativo)
    te_a = to_float(te_aer) or 0.0
    te_n = to_float(te_ana) or 0.0
    if te_a > 0 or te_n > 0:
        fator_te = 1.0 + max(-0.08, min(0.10, (te_a - 3.0) * 0.03 + (te_n - 1.0) * 0.015))
        p_total *= fator_te

    p_est = round(p_total, 1)
    if p_est < 45 or p_est > 450:
        return None
    return p_est



def estimar_calorias_kcal(dur_min, pot_w, fc_med, peso_atleta_kg=87.0, modalidade="road", te_aer=None):
    """
    Estima gasto calórico (kcal) quando a fonte não envia calorias (ex.: Strava/sessões sem kcal no banco):
    - Se houver potência média (W): trabalho mecânico (kJ = W * t_s / 1000) / eficiência metabólica (~0,235)
    - Caso contrário, usa MET/FC com peso da data da sessão.
    """
    if not dur_min or dur_min <= 0:
        return None
    dur_h = dur_min / 60.0
    if pot_w and pot_w > 0:
        # 1 kcal = 4,184 kJ; eficiência muscular ~23,5% => ~3,6 * P_w * horas
        kcal = (pot_w * dur_min * 60.0 / 1000.0) / 0.235 / 4.184
        return round(kcal)

    peso = peso_atleta_kg or 87.0
    met_base = {
        "road": 8.5,
        "gravel": 9.0,
        "mtb": 9.5,
        "indoor": 7.5,
        "ebike": 6.0,
        "forca": 5.0,
        "corrida": 9.8,
        "outro": 7.5,
    }.get(modalidade, 7.5)

    if fc_med and fc_med > 55:
        fator_fc = max(0.75, min(1.45, fc_med / 138.0))
        met_base *= fator_fc
    elif te_aer and to_float(te_aer):
        met_base *= max(0.85, min(1.30, 0.85 + (to_float(te_aer) * 0.12)))

    return round(met_base * peso * dur_h)


def estimar_tss(dur_min, pot_np, pot_med, fc_med, ftp=FTP_PADRAO):
    if not dur_min or dur_min <= 0:
        return 0.0
    p = pot_np or pot_med
    if p and ftp > 0:
        if_val = p / ftp
        return round(((dur_min * 60) * p * if_val) / (ftp * 3600) * 100, 1)
    if fc_med and FC_MAX > FC_REPOUSO and fc_med > FC_REPOUSO:
        r = (fc_med - FC_REPOUSO) / (FC_MAX - FC_REPOUSO)
        trimp = dur_min * r * 0.64 * (1.92 ** r)
        limiar = 60 * 0.85 * 0.64 * (1.92 ** 0.85)
        return round((trimp / limiar) * 100, 1)
    return round(dur_min * 0.55, 1)


def deduplicar_atividades(atividades):
    prioridade = {"garmin": 0, "strava": 1}
    ordenadas = sorted(
        atividades,
        key=lambda a: (a["data_hora"] or "", prioridade.get(a["fonte"], 9)),
        reverse=False,
    )

    aceitas = []
    for item in ordenadas:
        dt_item = None
        try:
            dt_item = datetime.strptime(item["data_hora"], "%Y-%m-%d %H:%M")
        except Exception:
            pass

        duplicada = False
        for prev in aceitas:
            if prev["data"] != item["data"]:
                continue
            dur_a = item["duracao_min"] or 0
            dur_b = prev["duracao_min"] or 0
            dur_diff = abs(dur_a - dur_b)
            dur_ok = dur_diff <= max(5.0, 0.12 * max(dur_a, dur_b, 1))

            hora_ok = True
            if dt_item and prev.get("_dt"):
                hora_ok = abs((dt_item - prev["_dt"]).total_seconds()) <= 20 * 60

            if dur_ok and hora_ok:
                if item["fonte"] == "garmin" and prev["fonte"] == "strava":
                    prev["duplicata"] = True
                    duplicada = False
                else:
                    duplicada = True
                break

        item["duplicata"] = duplicada
        item["_dt"] = dt_item
        aceitas.append(item)

    for a in aceitas:
        a.pop("_dt", None)

    return sorted(aceitas, key=lambda x: x["data_hora"] or "", reverse=True)


def calcular_pmc(atividades_dedup):
    carga_por_dia = {}
    for a in atividades_dedup:
        if a.get("duplicata"):
            continue
        d = a["data"]
        if not d:
            continue
        carga_por_dia[d] = carga_por_dia.get(d, 0.0) + (a.get("tss") or 0.0)

    if not carga_por_dia:
        return [], {"ctl": 0.0, "atl": 0.0, "tsb": 0.0}

    datas = sorted(carga_por_dia.keys())
    inicio = datetime.strptime(datas[0], "%Y-%m-%d").date()
    fim = max(date.today(), datetime.strptime(datas[-1], "%Y-%m-%d").date())

    ctl, atl = 0.0, 0.0
    serie = []
    atual = inicio
    while atual <= fim:
        ds = atual.strftime("%Y-%m-%d")
        tss = carga_por_dia.get(ds, 0.0)
        ctl = ctl + (tss - ctl) / 42.0
        atl = atl + (tss - atl) / 7.0
        tsb = ctl - atl
        serie.append({
            "data": ds,
            "tss": round(tss, 1),
            "ctl": round(ctl, 1),
            "atl": round(atl, 1),
            "tsb": round(tsb, 1),
        })
        atual += timedelta(days=1)

    ultimo = serie[-1]
    return serie[-120:], {"ctl": ultimo["ctl"], "atl": ultimo["atl"], "tsb": ultimo["tsb"]}


def main():
    db_url = os.getenv("DATABASE_URL", "").strip().strip('"').strip("'")
    if not db_url:
        raise SystemExit("Defina a variável de ambiente DATABASE_URL.")

    _, conn = get_db_connection(db_url)

    # 100% do histórico de treinos_sessoes (sem LIMIT)
    rows_strava = fetch_all_safe(
        conn,
        """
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
        """,
    )

    # 100% de garmin_atividades (sem LIMIT)
    rows_garmin = fetch_all_safe(
        conn,
        """
        SELECT
            id_garmin,
            data_hora_inicio AT TIME ZONE 'America/Sao_Paulo' AS data_hora,
            modalidade,
            nome_atividade,
            ROUND(COALESCE(duracao_seg, 0) / 60.0, 1) AS duracao_min,
            ROUND(COALESCE(distancia_m, 0) / 1000.0, 2) AS distancia_km,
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
            vo2max_estimado
        FROM garmin_atividades
        ORDER BY data_hora_inicio DESC
        """,
    )

    # 100% de garmin_saude_diaria
    rows_saude = fetch_all_safe(
        conn,
        """
        SELECT
            data::text AS data,
            sono_total_min,
            ROUND(COALESCE(sono_total_min, 0) / 60.0, 2) AS sono_horas,
            sono_profundo_min,
            sono_rem_min,
            sono_score,
            training_readiness_score,
            training_readiness_nivel,
            hrv_ultima_noite_ms,
            hrv_media_ms,
            hrv_status,
            body_battery_max,
            body_battery_min,
            estresse_medio,
            fc_repouso_bpm,
            vo2max_ciclismo,
            peso_kg
        FROM garmin_saude_diaria
        ORDER BY data DESC
        """,
    )

    # 100% de composicao_corporal
    rows_comp = fetch_all_safe(
        conn,
        """
        SELECT
            data_hora_medicao AT TIME ZONE 'America/Sao_Paulo' AS data_hora,
            origem,
            pontuacao_corporal,
            peso_kg,
            peso_alvo_kg,
            gordura_corporal_kg,
            gordura_corporal_pct,
            musculo_esqueletico_kg,
            massa_muscular_kg,
            agua_corporal_pct,
            imc,
            grau_gordura_visceral,
            taxa_metabolica_basal_kcal,
            idade_corporal
        FROM composicao_corporal
        ORDER BY data_hora_medicao DESC
        """,
    )

    conn.close()

    historico_pesos = construir_historico_pesos(rows_comp, rows_saude)

    atividades = []

    for r in rows_garmin:
        dh = fmt_dt(r.get("data_hora"))
        if not dh:
            continue
        mod_norm = normalizar_modalidade(r.get("modalidade"), r.get("nome_atividade"), to_float(r.get("distancia_km")), to_float(r.get("ganho_elev_m")))
        dur = to_float(r.get("duracao_min")) or 0.0
        dist = to_float(r.get("distancia_km")) or 0.0
        elev_val = round(to_float(r.get("ganho_elev_m")) or 0.0)
        pot_real = to_float(r.get("potencia_media_w"))
        pot_est_flag = False
        if pot_real and pot_real > 0:
            pot = pot_real
        else:
            peso_treino = obter_peso_na_data(dh[:10], historico_pesos)
            pot = estimar_potencia_fisica(mod_norm, dur, dist, elev_val, peso_treino, r.get("aerobic_training_effect"), r.get("anaerobic_training_effect"))
            pot_est_flag = pot is not None
        np_w = to_float(r.get("potencia_np_w"))
        if not np_w and pot_est_flag and pot:
            # Fator de variabilidade típico para pedal outdoor (~1.06)
            np_w = round(pot * 1.06, 1)
        fc = to_float(r.get("fc_media"))
        vel = round((dist / (dur / 60.0)), 1) if dur > 0 and dist > 0 else None
        ef = round((np_w or pot) / fc, 2) if (np_w or pot) and fc and fc > 0 else None
        tss = estimar_tss(dur, np_w, pot, fc)

        atividades.append({
            "id": f"g_{r.get('id_garmin')}",
            "fonte": "garmin",
            "data_hora": dh,
            "data": dh[:10],
            "modalidade": mod_norm,
            "modalidade_raw": r.get("modalidade"),
            "nome": (r.get("nome_atividade") or "Treino Garmin").strip(),
            "duracao_min": round(dur, 1),
            "distancia_km": round(dist, 2),
            "elevacao_m": elev_val,
            "vel_media_kmh": vel,
            "potencia_media_w": round(pot, 1) if pot else None,
            "potencia_np_w": round(np_w, 1) if np_w else None,
            "potencia_estimada": pot_est_flag,
            "potencia_max_w": round(to_float(r.get("potencia_max_w")), 1) if to_float(r.get("potencia_max_w")) else None,
            "fc_media": round(fc) if fc else None,
            "fc_max": round(to_float(r.get("fc_max"))) if to_float(r.get("fc_max")) else None,
            "cadencia_rpm": round(to_float(r.get("cadencia_media_rpm")), 1) if to_float(r.get("cadencia_media_rpm")) else None,
            "calorias": (
                round(to_float(r.get("calorias_kcal")))
                if to_float(r.get("calorias_kcal"))
                else estimar_calorias_kcal(
                    dur,
                    pot,
                    fc,
                    obter_peso_na_data(dh[:10], historico_pesos),
                    mod_norm,
                    r.get("aerobic_training_effect"),
                )
            ),
            "calorias_estimadas": not bool(to_float(r.get("calorias_kcal"))),
            "eficiencia": ef,
            "tss": tss,
            "training_load": round(to_float(r.get("training_load_garmin")), 1) if to_float(r.get("training_load_garmin")) else None,
            "te_aerobico": to_float(r.get("aerobic_training_effect")),
            "te_anaerobico": to_float(r.get("anaerobic_training_effect")),
            "vo2max": to_float(r.get("vo2max_estimado")),
        })

    for r in rows_strava:
        dh = fmt_dt(r.get("data_hora"))
        if not dh:
            continue
        mod_norm = normalizar_modalidade(r.get("modalidade"), r.get("nome_atividade"), to_float(r.get("distancia_km")), to_float(r.get("ganho_elev_m")))
        dur = to_float(r.get("duracao_min")) or 0.0
        if dur < 1.0:
            continue
        dist = to_float(r.get("distancia_km")) or 0.0
        elev_val = round(to_float(r.get("ganho_elev_m")) or 0.0)
        pot_real = to_float(r.get("potencia_media_w"))
        pot_est_flag = False
        if pot_real and pot_real > 0:
            pot = pot_real
        else:
            peso_treino = obter_peso_na_data(dh[:10], historico_pesos)
            pot = estimar_potencia_fisica(mod_norm, dur, dist, elev_val, peso_treino, r.get("aerobic_training_effect"), r.get("anaerobic_training_effect"))
            pot_est_flag = pot is not None
        np_w = to_float(r.get("potencia_np_w"))
        if not np_w and pot_est_flag and pot:
            np_w = round(pot * 1.06, 1)
        fc = to_float(r.get("fc_media"))
        vel = round((dist / (dur / 60.0)), 1) if dur > 0 and dist > 0 else None
        ef = round((np_w or pot) / fc, 2) if (np_w or pot) and fc and fc > 0 else None
        tss = to_float(r.get("carga_treino")) or estimar_tss(dur, np_w, pot, fc)

        atividades.append({
            "id": f"s_{r.get('id_externo')}",
            "fonte": "strava",
            "data_hora": dh,
            "data": dh[:10],
            "modalidade": mod_norm,
            "modalidade_raw": r.get("modalidade"),
            "nome": (r.get("nome_atividade") or "Atividade Strava").strip(),
            "duracao_min": round(dur, 1),
            "distancia_km": round(dist, 2),
            "elevacao_m": elev_val,
            "vel_media_kmh": vel,
            "potencia_media_w": round(pot, 1) if pot else None,
            "potencia_np_w": round(np_w, 1) if np_w else None,
            "potencia_estimada": pot_est_flag,
            "potencia_max_w": None,
            "fc_media": round(fc) if fc else None,
            "fc_max": round(to_float(r.get("fc_max"))) if to_float(r.get("fc_max")) else None,
            "cadencia_rpm": round(to_float(r.get("cadencia_media_rpm")), 1) if to_float(r.get("cadencia_media_rpm")) else None,
            "calorias": estimar_calorias_kcal(
                dur,
                pot,
                fc,
                obter_peso_na_data(dh[:10], historico_pesos),
                mod_norm,
                None,
            ),
            "calorias_estimadas": True,
            "eficiencia": ef,
            "tss": round(tss, 1),
            "training_load": None,
            "te_aerobico": None,
            "te_anaerobico": None,
            "vo2max": None,
        })

    atividades = deduplicar_atividades(atividades)
    pmc_serie, pmc_atual = calcular_pmc(atividades)

    saude = {}
    for r in rows_saude:
        d = fmt_date(r.get("data"))
        if not d:
            continue
        saude[d] = {
            "data": d,
            "sono_min": to_float(r.get("sono_total_min")),
            "sono_horas": to_float(r.get("sono_horas")),
            "sono_profundo": to_float(r.get("sono_profundo_min")),
            "sono_rem": to_float(r.get("sono_rem_min")),
            "sono_score": to_float(r.get("sono_score")),
            "readiness": to_float(r.get("training_readiness_score")),
            "readiness_nivel": r.get("training_readiness_nivel"),
            "hrv": to_float(r.get("hrv_ultima_noite_ms")),
            "hrv_media": to_float(r.get("hrv_media_ms")),
            "hrv_status": r.get("hrv_status"),
            "bb_max": to_float(r.get("body_battery_max")),
            "bb_min": to_float(r.get("body_battery_min")),
            "estresse": to_float(r.get("estresse_medio")),
            "fc_repouso": to_float(r.get("fc_repouso_bpm")),
            "vo2max": to_float(r.get("vo2max_ciclismo")),
        }

    composicao = []
    for r in rows_comp:
        d = fmt_date(r.get("data_hora"))
        if not d:
            continue
        composicao.append({
            "data_hora": fmt_dt(r.get("data_hora")),
            "data": d,
            "score": to_float(r.get("pontuacao_corporal")),
            "peso_kg": to_float(r.get("peso_kg")),
            "peso_alvo_kg": to_float(r.get("peso_alvo_kg")),
            "gordura_kg": to_float(r.get("gordura_corporal_kg")),
            "gordura_pct": to_float(r.get("gordura_corporal_pct")),
            "musculo_esq_kg": to_float(r.get("musculo_esqueletico_kg")),
            "massa_muscular_kg": to_float(r.get("massa_muscular_kg")),
            "agua_pct": to_float(r.get("agua_corporal_pct")),
            "imc": to_float(r.get("imc")),
            "visceral": to_float(r.get("grau_gordura_visceral")),
            "tmb_kcal": to_float(r.get("taxa_metabolica_basal_kcal")),
            "idade_corporal": to_float(r.get("idade_corporal")),
        })

    payload = {
        "gerado_em": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "atleta": "Carlos Eduardo",
        "ftp_padrao": FTP_PADRAO,
        "resumo": pmc_atual,
        "pmc_120d": pmc_serie,
        "atividades": atividades,
        "saude_por_data": saude,
        "composicao": composicao,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    print(
        f"OK! {OUTPUT_PATH} gerado com {len(atividades)} atividades "
        f"({sum(1 for a in atividades if not a['duplicata'])} únicas), "
        f"{len(saude)} dias saúde Garmin e {len(composicao)} medições Relaxmedic."
    )


if __name__ == "__main__":
    main()
