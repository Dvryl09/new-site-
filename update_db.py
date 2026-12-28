import json
import math
import os
from datetime import datetime, timedelta, timezone
import requests

API_KEY = os.environ.get("APISPORTS_KEY", "a49986c5a0442600a0e0d88f6fbcfca0")
DB_FILE = "database.json"
HEADERS = {"x-apisports-key": API_KEY}

# Paramètres du modèle statistique par sport
MODEL_CFG = {
    "football": {"k": 20, "hfa": 65, "avg": 1.35, "line": 2.5, "scale": 1.5},
    "basketball": {"k": 20, "hfa": 70, "avg": 112.0, "line": 224.5, "scale": 16.0},
    "hockey": {"k": 10, "hfa": 35, "avg": 3.0, "line": 5.5, "scale": 2.2},
}

SPORTS = {
    "football": {
        "url": "https://api-sports.io",
        "done": ("FT", "AET", "PEN"),
        "upcoming": ("NS", "TBD"),
        "extract": lambda i: {
            "id": f"foot-{i['fixture']['id']}",
            "sport": "football",
            "date": (i["fixture"].get("date") or "")[:10],
            "time": (i["fixture"].get("date") or "")[11:16],
            "league": f"{i['league'].get('country', '')} - {i['league'].get('name', '')}",
            "status": i["fixture"]["status"].get("short", ""),
            "home": i["teams"]["home"].get("name", ""),
            "away": i["teams"]["away"].get("name", ""),
            "score_home": i["goals"].get("home"),
            "score_away": i["goals"].get("away"),
        },
    },
    "basketball": {
        "url": "https://api-sports.io",
        "done": ("FT", "AOT"),
        "upcoming": ("NS",),
        "extract": lambda i: {
            "id": f"basket-{i['id']}",
            "sport": "basketball",
            "date": (i.get("date") or "")[:10],
            "time": (i.get("date") or "")[11:16],
            "league": f"{i['country'].get('name', '')} - {i['league'].get('name', '')}",
            "status": i["status"].get("short", ""),
            "home": i["teams"]["home"].get("name", ""),
            "away": i["teams"]["away"].get("name", ""),
            "score_home": i["scores"]["home"].get("total"),
            "score_away": i["scores"]["away"].get("total"),
        },
    },
    "hockey": {
        "url": "https://api-sports.io",
        "done": ("FT", "AOT", "AP"),
        "upcoming": ("NS",),
        "extract": lambda i: {
            "id": f"hockey-{i['id']}",
            "sport": "hockey",
            "date": (i.get("date") or "")[:10],
            "time": (i.get("date") or "")[11:16],
            "league": f"{i['country'].get('name', '')} - {i['league'].get('name', '')}",
            "status": i["status"].get("short", ""),
            "home": i["teams"]["home"].get("name", ""),
            "away": i["teams"]["away"].get("name", ""),
            "score_home": i["scores"].get("home"),
            "score_away": i["scores"].get("away"),
        },
    },
}


def load_db():
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("matches", data) if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def compute_ratings(matches):
    """Calcule le score Elo et la moyenne de buts/points de chaque équipe."""
    teams = {}
    for m in sorted(matches, key=lambda x: x["date"] + x["time"]):
        if m["score_home"] is None or m["score_away"] is None:
            continue
        if m["status"] not in SPORTS[m["sport"]]["done"]:
            continue

        cfg = MODEL_CFG[m["sport"]]
        h = teams.setdefault(m["home"], {"elo": 1500.0, "pf": [], "pa": []})
        a = teams.setdefault(m["away"], {"elo": 1500.0, "pf": [], "pa": []})

        diff = h["elo"] + cfg["hfa"] - a["elo"]
        exp = 1 / (1 + 10 ** (-diff / 400))
        res = (
            1.0
            if m["score_home"] > m["score_away"]
            else (0.0 if m["score_home"] < m["score_away"] else 0.5)
        )

        delta = cfg["k"] * (res - exp)
        h["elo"] += delta
        a["elo"] -= delta
        h["pf"].append(m["score_home"])
        h["pa"].append(m["score_away"])
        a["pf"].append(m["score_away"])
        a["pa"].append(m["score_home"])
    return teams


def make_prediction(m, teams):
    """Génère le pronostic (vainqueur, confiance, total Plus/Moins)."""
    cfg = MODEL_CFG[m["sport"]]
    h = teams.get(m["home"], {"elo": 1500.0, "pf": [], "pa": []})
    a = teams.get(m["away"], {"elo": 1500.0, "pf": [], "pa": []})

    diff = h["elo"] + cfg["hfa"] - a["elo"]
    p_home = 1 / (1 + 10 ** (-diff / 400))

    avg_h_pf = (sum(h["pf"][-10:]) / len(h["pf"][-10:])) if h["pf"] else cfg["avg"]
    avg_a_pa = (sum(a["pa"][-10:]) / len(a["pa"][-10:])) if a["pa"] else cfg["avg"]
    avg_a_pf = (sum(a["pf"][-10:]) / len(a["pf"][-10:])) if a["pf"] else cfg["avg"]
    avg_h_pa = (sum(h["pa"][-10:]) / len(h["pa"][-10:])) if h["pa"] else cfg["avg"]

    exp_home = (avg_h_pf + avg_a_pa) / 2
    exp_away = (avg_a_pf + avg_h_pa) / 2
    exp_total = round(exp_home + exp_away, 1)

    z = (exp_total - cfg["line"]) / cfg["scale"]
    p_over = 1 / (1 + math.exp(-1.7 * z))

    return {
        "pick": m["home"] if p_home >= 0.5 else m["away"],
        "pick_side": "home" if p_home >= 0.5 else "away",
        "confidence": round(max(p_home, 1 - p_home) * 100, 1),
        "line": cfg["line"],
        "exp_total": exp_total,
        "ou": "Plus" if p_over >= 0.5 else "Moins",
        "ou_conf": round(max(p_over, 1 - p_over) * 100, 1),
    }


def compute_stats(matches):
    """Calcule le bilan global des pronostics terminés."""
    settled = [m["pred"] for m in matches if "pred" in m and "won" in m["pred"]]
    wins = sum(1 for p in settled if p["won"])
    ou_settled = [m["pred"] for m in matches if "pred" in m and "ou_won" in m["pred"]]
    ou_wins = sum(1 for p in ou_settled if p["ou_won"])
    return {
        "total": len(settled),
        "wins": wins,
        "win_rate": round((wins / len(settled)) * 100, 1) if settled else None,
        "ou_rate": round((ou_wins / len(ou_settled)) * 100, 1) if ou_settled else None,
    }


def main():
    db = load_db()
    now = datetime.now(timezone.utc)
    today = now.date()
    dates = [str(today - timedelta(days=1)), str(today), str(today + timedelta(days=1))]

    for sport, cfg in SPORTS.items():
        for d in dates:
            try:
                resp = requests.get(cfg["url"], headers=HEADERS, params={"date": d}, timeout=25)
                resp.raise_for_status()
                payload = resp.json()
                if payload.get("errors"):
                    print(f"Alerte API {sport} ({d}): {payload['errors']}")
                for item in payload.get("response", []):
                    match = cfg["extract"](item)
                    if match["id"] in db and "pred" in db[match["id"]]:
                        match["pred"] = db[match["id"]]["pred"]
                    db[match["id"]] = match
            except Exception as e:
                print(f"Erreur {sport} ({d}): {e}")

    teams = compute_ratings(list(db.values()))

    for m in db.values():
        if m["status"] in SPORTS[m["sport"]]["upcoming"] and "pred" not in m:
            m["pred"] = make_prediction(m, teams)
        elif m["status"] in SPORTS[m["sport"]]["done"] and "pred" in m and m["score_home"] is not None:
            if m["score_home"] != m["score_away"]:
                winner = "home" if m["score_home"] > m["score_away"] else "away"
                m["pred"]["won"] = m["pred"]["pick_side"] == winner
            total = m["score_home"] + m["score_away"]
            m["pred"]["ou_won"] = (total > m["pred"]["line"]) == (m["pred"]["ou"] == "Plus")

    limite = str(today - timedelta(days=30))
    db = {k: v for k, v in db.items() if v.get("date", "") >= limite}

    output = {
        "updated": now.strftime("%Y-%m-%d %H:%M UTC"),
        "stats": compute_stats(list(db.values())),
        "matches": db,
    }

    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Succès : {len(db)} matchs enregistrés.")


if __name__ == "__main__":
    main()
