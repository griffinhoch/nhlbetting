"""
NHL Regular Season Prediction Model
===================================
Data-informed regular-season predictions for Over/Under, Moneyline, and Puck Line.

This version is built for regular-season games:
  - Uses all active NHL teams from the live standings endpoint
  - Uses regular-season team/game/goalie stats only (gameTypeId=2)
  - Removes playoff-specific prompts such as round, game number, series score, and elimination games
  - Uses recent form, head-to-head, goalie stats, rest, home ice, and betting lines

Important: This is a betting helper, not a guarantee. Use small units and track results.
"""

import time
import pickle
import os
import pandas as pd
import numpy as np
import requests

WEB_BASE   = "https://api-web.nhle.com/v1"
STATS_BASE = "https://api.nhle.com/stats/rest/en"
TIMEOUT    = 15
N_RECENT   = 15
CURRENT_SEASON = "20262027"  # 2026-2027 NHL season
LEAGUE_AVG_SV = 0.905

# Regular-season fallback assumptions. These are intentionally conservative.
HISTORICAL = {
    "avg_total":          6.20,
    "home_win_rate":      0.535,
    "home_pl_cover_rate": 0.315,
}

TEAM_NAME_TO_ABBREV = {
    "Boston Bruins": "BOS",         "Buffalo Sabres": "BUF",
    "Detroit Red Wings": "DET",     "Florida Panthers": "FLA",
    "Montreal Canadiens": "MTL",    "Montréal Canadiens": "MTL",
    "Ottawa Senators": "OTT",       "Tampa Bay Lightning": "TBL",
    "Toronto Maple Leafs": "TOR",   "Carolina Hurricanes": "CAR",
    "Columbus Blue Jackets": "CBJ", "New Jersey Devils": "NJD",
    "New York Islanders": "NYI",    "New York Rangers": "NYR",
    "Philadelphia Flyers": "PHI",   "Pittsburgh Penguins": "PIT",
    "Washington Capitals": "WSH",   "Chicago Blackhawks": "CHI",
    "Colorado Avalanche": "COL",    "Dallas Stars": "DAL",
    "Minnesota Wild": "MIN",        "Nashville Predators": "NSH",
    "St. Louis Blues": "STL",       "Winnipeg Jets": "WPG",
    "Utah Hockey Club": "UTA",      "Utah Mammoth": "UTA",
    "Anaheim Ducks": "ANA",         "Calgary Flames": "CGY",
    "Edmonton Oilers": "EDM",       "Los Angeles Kings": "LAK",
    "San Jose Sharks": "SJS",       "Seattle Kraken": "SEA",
    "Vancouver Canucks": "VAN",     "Vegas Golden Knights": "VGK",
    "Arizona Coyotes": "ARI",
}

MODEL_FEATURES = [
    "home_gf_pg", "home_ga_pg", "home_pp_pct", "home_pk_pct",
    "home_shots_pg", "home_sa_pg", "home_goal_diff",
    "home_goalie_sv", "home_goalie_gaa",
    "away_gf_pg", "away_ga_pg", "away_pp_pct", "away_pk_pct",
    "away_shots_pg", "away_sa_pg", "away_goal_diff",
    "away_goalie_sv", "away_goalie_gaa",
    "implied_total", "home_off_vs_away_def", "away_off_vs_home_def",
    "goalie_sv_diff", "pp_matchup", "pk_matchup",
    "home_days_rest", "away_days_rest", "rest_advantage",
    "home_recent_gf", "home_recent_ga", "home_recent_total",
    "home_recent_win_pct", "home_recent_margin",
    "away_recent_gf", "away_recent_ga", "away_recent_total",
    "away_recent_win_pct", "away_recent_margin",
    "h2h_games", "h2h_total", "h2h_home_win_pct", "h2h_home_margin",
]


def normalize_abbrev(value):
    if isinstance(value, dict):
        return value.get("default", "")
    return str(value or "")


def get_json(url):
    resp = requests.get(url, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


# ── TEAM STATS ────────────────────────────────────────────────────────────────

def get_team_stats(season=CURRENT_SEASON):
    standings = {}
    for entry in get_json(f"{WEB_BASE}/standings/now").get("standings", []):
        abbrev = normalize_abbrev(entry.get("teamAbbrev", ""))
        if not abbrev:
            continue
        gp = entry.get("gamesPlayed", 0) or 0
        standings[abbrev] = {
            "team":             abbrev,
            "gp":               gp,
            "wins":             entry.get("wins", 0),
            "losses":           entry.get("losses", 0),
            "ot_losses":        entry.get("otLosses", 0),
            "points":           entry.get("points", 0),
            "points_pct":       entry.get("pointPct", 0),
            "goals_for_pg":     round(entry.get("goalFor", 0) / gp, 4) if gp else 0,
            "goals_against_pg": round(entry.get("goalAgainst", 0) / gp, 4) if gp else 0,
        }

    rest_url = (
        f"{STATS_BASE}/team/summary"
        f"?cayenneExp=seasonId={season}%20and%20gameTypeId=2"
        f"&limit=40&sort=points&dir=desc"
    )
    for t in get_json(rest_url).get("data", []):
        abbrev = normalize_abbrev(t.get("teamAbbrevs") or t.get("teamAbbrev", ""))
        if not abbrev:
            abbrev = TEAM_NAME_TO_ABBREV.get(t.get("teamFullName", ""), "")
        if abbrev and abbrev in standings:
            standings[abbrev].update({
                "pp_pct":           t.get("powerPlayPct", 0),
                "pk_pct":           t.get("penaltyKillPct", 0),
                "shots_for_pg":     t.get("shotsForPerGame", 0),
                "shots_against_pg": t.get("shotsAgainstPerGame", 0),
            })

    df = pd.DataFrame(list(standings.values()))
    df["goal_diff_pg"] = df["goals_for_pg"] - df["goals_against_pg"]
    for col in ["pp_pct", "pk_pct", "shots_for_pg", "shots_against_pg"]:
        df[col] = df[col].fillna(0) if col in df.columns else 0
    return df.sort_values("team").reset_index(drop=True)


def get_all_teams(team_stats):
    """Use every team available in live standings."""
    return sorted(team_stats["team"].dropna().unique().tolist())


# ── GAME LOGS ─────────────────────────────────────────────────────────────────

def get_team_game_log(team, season=CURRENT_SEASON, game_type=2):
    rows = []
    for game in get_json(f"{WEB_BASE}/club-schedule-season/{team}/{season}").get("games", []):
        if game.get("gameType") != game_type:
            continue
        is_home  = game.get("homeTeam", {}).get("abbrev") == team
        opp_key  = "awayTeam" if is_home else "homeTeam"
        team_key = "homeTeam" if is_home else "awayTeam"
        ts = game.get(team_key, {}).get("score")
        os = game.get(opp_key,  {}).get("score")
        if ts is None or os is None:
            continue
        rows.append({
            "game_id":    game.get("id"),
            "date":       game.get("gameDate"),
            "game_type":  game_type,
            "team":       team,
            "opponent":   game.get(opp_key, {}).get("abbrev"),
            "is_home":    is_home,
            "team_score": ts,
            "opp_score":  os,
            "total_goals": ts + os,
            "win":        int(ts > os),
            "margin":     ts - os,
            "covered_pl": int((ts - os) >= 1.5),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    return df


def get_all_teams_game_logs(teams, season=CURRENT_SEASON):
    frames = []
    for team in teams:
        try:
            frames.append(get_team_game_log(team, season, game_type=2))
        except Exception as e:
            print(f"  ! {team}: {e}")
        time.sleep(0.15)
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["team", "date"]).reset_index(drop=True)


# ── GOALIE STATS ──────────────────────────────────────────────────────────────

def _fetch_goalie_stats(season, game_type=2, min_games=3):
    url = (
        f"{STATS_BASE}/goalie/summary"
        f"?cayenneExp=seasonId={season}%20and%20gameTypeId={game_type}"
        f"&limit=200&sort=wins&dir=desc"
    )
    rows = []
    for g in get_json(url).get("data", []):
        if g.get("gamesPlayed", 0) < min_games:
            continue
        abbrev = normalize_abbrev(g.get("teamAbbrevs") or g.get("teamAbbrev", ""))
        if not abbrev:
            abbrev = TEAM_NAME_TO_ABBREV.get(g.get("teamFullName", ""), "")
        rows.append({
            "player_id": g.get("playerId"),
            "name":      g.get("goalieFullName", ""),
            "team":      abbrev,
            "game_type": game_type,
            "gp":        g.get("gamesPlayed", 0),
            "wins":      g.get("wins", 0),
            "save_pct":  round(g.get("savePct", 0), 4),
            "gaa":       round(g.get("goalsAgainstAverage", 0), 3),
            "shutouts":  g.get("shutouts", 0),
        })
    return pd.DataFrame(rows)


def get_combined_goalie_stats(season=CURRENT_SEASON):
    df = _fetch_goalie_stats(season, game_type=2, min_games=3)
    if df.empty:
        return df
    return df.sort_values(["team", "gp"], ascending=[True, False]).reset_index(drop=True)


def _team_goalies(team, goalie_stats):
    if goalie_stats.empty or "team" not in goalie_stats.columns:
        return pd.DataFrame()
    mask = goalie_stats["team"].str.contains(team, na=False, regex=False)
    return goalie_stats[mask].sort_values("gp", ascending=False).reset_index(drop=True)


def _search_goalie(query, goalie_stats):
    if goalie_stats.empty:
        return None
    q = query.strip().lower()
    mask = goalie_stats["name"].str.lower().str.contains(q, na=False, regex=False)
    matches = goalie_stats[mask]
    return matches.sort_values("gp", ascending=False).iloc[0] if not matches.empty else None


def prompt_goalie(label, team, goalie_stats):
    goalies = _team_goalies(team, goalie_stats)
    print(f"\n  Known goalies for {team}:")
    if goalies.empty:
        print("    (none found)")
    else:
        for i, row in goalies.iterrows():
            print(f"    [{i+1}] {row['name']:<25} SV%: {row['save_pct']:.3f}  "
                  f"GAA: {row['gaa']:.2f}  GP: {row['gp']}")
    user = input(f"\n  {label.capitalize()} starter (name, #, or Enter for default): ").strip()
    if not user:
        if not goalies.empty:
            g = goalies.iloc[0]
            print(f"  -> Using {g['name']} (SV%: {g['save_pct']:.3f}, GAA: {g['gaa']:.2f})")
            return g.to_dict()
        return None
    if user.isdigit():
        idx = int(user) - 1
        if 0 <= idx < len(goalies):
            g = goalies.iloc[idx]
            print(f"  -> Selected {g['name']} (SV%: {g['save_pct']:.3f}, GAA: {g['gaa']:.2f})")
            return g.to_dict()
    g = _search_goalie(user, goalie_stats)
    if g is not None:
        print(f"  -> Found {g['name']} (SV%: {g['save_pct']:.3f}, GAA: {g['gaa']:.2f})")
        return g.to_dict()
    print(f"  ! Not found — using league-average goalie stats for {team}")
    return None


# ── REGULAR SEASON CONTEXT PROMPT ─────────────────────────────────────────────

def prompt_game_context():
    """Ask only for regular-season context."""
    print("\n" + "=" * 60)
    print("  GAME CONTEXT")
    print("=" * 60)
    ctx = {}

    print("\n  Days rest since last game:")
    hr = input("  Home team days rest (e.g. 1, 2, or Enter for 2): ").strip()
    ar = input("  Away team days rest (e.g. 1, 2, or Enter for 2): ").strip()
    ctx["home_days_rest"] = float(hr) if hr.replace('.', '', 1).isdigit() else 2.0
    ctx["away_days_rest"] = float(ar) if ar.replace('.', '', 1).isdigit() else 2.0
    ctx["rest_advantage"] = ctx["home_days_rest"] - ctx["away_days_rest"]

    b2b = input("  Is either team on a back-to-back? (HOME/AWAY/BOTH/NONE, Enter for NONE): ").strip().upper()
    ctx["home_b2b"] = int(b2b in ("HOME", "BOTH"))
    ctx["away_b2b"] = int(b2b in ("AWAY", "BOTH"))

    return ctx


# ── FEATURE BUILDER ───────────────────────────────────────────────────────────

def build_matchup_features(home_team, away_team, team_stats, game_logs,
                            game_ctx, home_goalie=None, away_goalie=None):
    features = {}

    for prefix, team in [("home", home_team), ("away", away_team)]:
        row = team_stats[team_stats["team"] == team]
        if row.empty:
            print(f"  ! No season stats for {team}")
            continue
        row = row.iloc[0]
        features[f"{prefix}_gf_pg"]     = row.get("goals_for_pg", 0)
        features[f"{prefix}_ga_pg"]     = row.get("goals_against_pg", 0)
        features[f"{prefix}_pp_pct"]    = row.get("pp_pct", 0)
        features[f"{prefix}_pk_pct"]    = row.get("pk_pct", 0)
        features[f"{prefix}_goal_diff"] = row.get("goal_diff_pg", 0)
        features[f"{prefix}_shots_pg"]  = row.get("shots_for_pg", 0)
        features[f"{prefix}_sa_pg"]     = row.get("shots_against_pg", 0)
        features[f"{prefix}_points_pct"] = row.get("points_pct", 0)

        team_logs = game_logs[game_logs["team"] == team].sort_values("date")
        recent = team_logs.tail(N_RECENT)
        if not recent.empty:
            features[f"{prefix}_recent_gf"]      = recent["team_score"].mean()
            features[f"{prefix}_recent_ga"]      = recent["opp_score"].mean()
            features[f"{prefix}_recent_total"]   = recent["total_goals"].mean()
            features[f"{prefix}_recent_win_pct"] = recent["win"].mean()
            features[f"{prefix}_recent_margin"]  = recent["margin"].mean()

    # Goalie features
    for prefix, goalie in [("home", home_goalie), ("away", away_goalie)]:
        sv = goalie.get("save_pct", LEAGUE_AVG_SV) if goalie else LEAGUE_AVG_SV
        gaa = goalie.get("gaa", 2.8) if goalie else 2.8
        features[f"{prefix}_goalie_sv"]  = sv
        features[f"{prefix}_goalie_gaa"] = gaa

    hgf = features.get("home_gf_pg", 0)
    aga = features.get("away_ga_pg", 0)
    agf = features.get("away_gf_pg", 0)
    hga = features.get("home_ga_pg", 0)

    features["implied_total"]        = hgf + agf
    features["implied_total_v2"]     = ((hgf + aga) / 2) + ((agf + hga) / 2)
    features["home_off_vs_away_def"] = hgf - aga
    features["away_off_vs_home_def"] = agf - hga
    features["goalie_sv_diff"]       = features.get("home_goalie_sv", LEAGUE_AVG_SV) - features.get("away_goalie_sv", LEAGUE_AVG_SV)
    features["pp_matchup"]           = features.get("home_pp_pct", 0) - features.get("away_pk_pct", 0)
    features["pk_matchup"]           = features.get("home_pk_pct", 0) - features.get("away_pp_pct", 0)
    features["special_teams_edge"]   = (features.get("home_pp_pct", 0) * (1 - features.get("away_pk_pct", 0)) -
                                         features.get("away_pp_pct", 0) * (1 - features.get("home_pk_pct", 0)))

    features.update(game_ctx)

    # Regular-season head-to-head
    h2h = game_logs[
        (game_logs["team"] == home_team) & (game_logs["opponent"] == away_team)
    ].sort_values("date")
    if not h2h.empty:
        features["h2h_games"]        = len(h2h)
        features["h2h_total"]        = h2h["total_goals"].mean()
        features["h2h_home_win_pct"] = h2h["win"].mean()
        features["h2h_home_margin"]  = h2h["margin"].mean()
    else:
        features["h2h_games"] = 0
        features["h2h_total"] = 0
        features["h2h_home_win_pct"] = 0.5
        features["h2h_home_margin"] = 0

    return features


# ── PREDICTION ENGINE ─────────────────────────────────────────────────────────

def american_to_prob(odds):
    if odds < 0:
        return (-odds) / (-odds + 100)
    return 100 / (odds + 100)


def remove_vig(home_odds, away_odds):
    h = american_to_prob(home_odds)
    a = american_to_prob(away_odds)
    t = h + a
    return h / t, a / t


def prompt_lines():
    print("\n" + "=" * 60)
    print("  BETTING LINES  (press Enter to skip any)")
    print("=" * 60)
    lines = {}
    raw = input("\n  Over/Under total (e.g. 6.5): ").strip()
    if raw:
        try:
            lines["total"] = float(raw)
        except ValueError:
            print("  ! Invalid")
    rh = input("  Home moneyline (e.g. -150): ").strip()
    ra = input("  Away moneyline (e.g. +130): ").strip()
    if rh and ra:
        try:
            lines["ml_home"] = int(rh)
            lines["ml_away"] = int(ra)
        except ValueError:
            print("  ! Invalid moneyline")
    rs = input("  Puck line -1.5 side (HOME or AWAY): ").strip().upper()
    rf = input("  Favorite -1.5 odds (e.g. +115): ").strip()
    rd = input("  Underdog +1.5 odds (e.g. -135): ").strip()
    if rs in ("HOME", "AWAY"):
        lines["pl_side"] = rs
        try:
            if rf:
                lines["pl_fav_odds"] = int(rf)
            if rd:
                lines["pl_dog_odds"] = int(rd)
        except ValueError:
            print("  ! Invalid puck line odds")
    return lines


def make_prediction(home_team, away_team, features, lines, models=None):
    print("\n" + "=" * 60)
    print(f"  REGULAR SEASON PREDICTION: {home_team} (home) vs {away_team} (away)")
    print(f"  Rest: {home_team} {features.get('home_days_rest', 2):.0f} days | "
          f"{away_team} {features.get('away_days_rest', 2):.0f} days")
    print("=" * 60)

    # Do not use old playoff-trained models by default. They expect playoff features and can mislead in RS.
    model_total = None
    model_home_prob = None
    model_pl_prob = None
    if models and models.get("model_context") == "regular_season":
        try:
            # Use the exact feature list saved with the regular-season model.
            # This prevents feature-count mismatches if the pipeline has extra live features.
            model_features = models.get("features", MODEL_FEATURES)
            feat_vec_raw = np.array([[features.get(f, 0) for f in model_features]])

            # Only the totals model may be scaled. ML and puck-line models were trained on raw X.
            feat_vec_total = (
                models["scaler"].transform(feat_vec_raw)
                if models.get("totals_scaled", False)
                else feat_vec_raw
            )

            model_total = float(models["totals_model"].predict(feat_vec_total)[0])
            model_home_prob = float(models["ml_model"].predict_proba(feat_vec_raw)[0][1])
            model_pl_prob = float(models["pl_model"].predict_proba(feat_vec_raw)[0][1])
        except Exception as e:
            print(f"  ! Regular-season model prediction failed: {e}")
    elif models:
        print("  ! Found a model file, but it does not say model_context='regular_season'.")
        print("    Skipping it so a playoff-trained model does not affect regular-season picks.")

    # ── TOTALS ───────────────────────────────────────────────────────────────
    raw_goalie_adj = sum(
        (LEAGUE_AVG_SV - features.get(f"{p}_goalie_sv", LEAGUE_AVG_SV)) * 15
        for p in ("home", "away")
    )
    goalie_adj = max(-0.40, min(0.40, raw_goalie_adj))
    b2b_adj = 0.08 * features.get("home_b2b", 0) + 0.08 * features.get("away_b2b", 0)

    sources = []
    if features.get("implied_total_v2", 0) > 0:
        sources.append((features["implied_total_v2"] + goalie_adj + b2b_adj, 0.50))
    elif features.get("implied_total", 0) > 0:
        sources.append((features["implied_total"] + goalie_adj + b2b_adj, 0.40))

    if features.get("home_recent_total", 0) > 0 and features.get("away_recent_total", 0) > 0:
        recent_implied = (
            (features["home_recent_gf"] + features["away_recent_ga"]) / 2 +
            (features["away_recent_gf"] + features["home_recent_ga"]) / 2
        )
        sources.append((recent_implied + goalie_adj + b2b_adj, 0.35))

    if features.get("h2h_total", 0) > 0:
        sources.append((features["h2h_total"] + goalie_adj, 0.10))

    if sources:
        w = sum(wt for _, wt in sources)
        rule_total = sum(v * wt for v, wt in sources) / w
    else:
        rule_total = HISTORICAL["avg_total"] + goalie_adj + b2b_adj

    if model_total is not None:
        predicted_total = model_total * 0.5 + rule_total * 0.5
        total_source = f"regular-season model ({model_total:.2f}) + rules ({rule_total:.2f})"
    else:
        predicted_total = rule_total
        total_source = "regular-season rule-based"

    print(f"\n  TOTALS  [{total_source}]")
    print(f"    Predicted total       : {predicted_total:.2f}")
    print(f"    Context adjustments   : goalie={goalie_adj:+.2f}  b2b={b2b_adj:+.2f}")
    if features.get("h2h_games", 0) > 0:
        print(f"    H2H this season       : {features['h2h_total']:.2f} goals/game  "
              f"({int(features['h2h_games'])} games)")

    if "total" in lines:
        book = lines["total"]
        edge = predicted_total - book
        if abs(edge) < 0.20:
            rec = "PASS (too close)"
        elif edge > 0:
            rec = f"OVER {book}"
        else:
            rec = f"UNDER {book}"
        print(f"    Book line             : {book}")
        print(f"    Edge                  : {edge:+.2f}")
        print(f"    Recommendation        : {rec}")

    # ── MONEYLINE ────────────────────────────────────────────────────────────
    home_edge = (
          features.get("home_goal_diff", 0)             * 0.055
        + features.get("home_off_vs_away_def", 0)       * 0.035
        + features.get("home_recent_margin", 0)         * 0.045
        + features.get("home_recent_win_pct", 0.5)      * 0.080
        - features.get("away_recent_win_pct", 0.5)      * 0.080
        + features.get("h2h_home_margin", 0)            * 0.020
        + features.get("special_teams_edge", 0)         * 0.200
        + (features.get("home_goalie_sv", LEAGUE_AVG_SV) - LEAGUE_AVG_SV) * 2.0
        - (features.get("away_goalie_sv", LEAGUE_AVG_SV) - LEAGUE_AVG_SV) * 2.0
        + features.get("rest_advantage", 0)             * 0.010
        - features.get("home_b2b", 0)                   * 0.025
        + features.get("away_b2b", 0)                   * 0.025
        + 0.030  # home ice in regular season
    )
    home_edge = max(-0.18, min(0.18, home_edge))
    rule_home_prob = min(0.78, max(0.22, HISTORICAL["home_win_rate"] + home_edge))

    if model_home_prob is not None:
        home_win_prob = model_home_prob * 0.5 + rule_home_prob * 0.5
        ml_source = f"regular-season model ({model_home_prob:.1%}) + rules ({rule_home_prob:.1%})"
    else:
        home_win_prob = rule_home_prob
        ml_source = f"regular-season rules ({rule_home_prob:.1%})"

    home_win_prob = min(0.78, max(0.22, home_win_prob))
    away_win_prob = 1 - home_win_prob

    print(f"\n  MONEYLINE  [{ml_source}]")
    print(f"    Model home win prob   : {home_win_prob:.1%}")
    print(f"    Model away win prob   : {away_win_prob:.1%}")

    if "ml_home" in lines:
        book_h, book_a = remove_vig(lines["ml_home"], lines["ml_away"])
        h_edge = home_win_prob - book_h
        a_edge = away_win_prob - book_a
        print(f"    Book home (no vig)    : {book_h:.1%}  ({lines['ml_home']:+d})")
        print(f"    Book away (no vig)    : {book_a:.1%}  ({lines['ml_away']:+d})")
        print(f"    Home edge             : {h_edge:+.1%}")
        print(f"    Away edge             : {a_edge:+.1%}")
        if max(h_edge, a_edge) < 0.03:
            ml_rec = "PASS (edge < 3%)"
        elif h_edge >= a_edge:
            ml_rec = f"BET {home_team} ML ({lines['ml_home']:+d})"
        else:
            ml_rec = f"BET {away_team} ML ({lines['ml_away']:+d})"
        print(f"    Recommendation        : {ml_rec}")

    # ── PUCK LINE ─────────────────────────────────────────────────────────────
    COVER_DISCOUNT = 0.20  # regular-season -1.5 is generally harder than ML
    home_cover_prob = max(0.12, min(0.68, home_win_prob - COVER_DISCOUNT))
    away_cover_prob = max(0.12, min(0.68, away_win_prob - COVER_DISCOUNT))

    if model_pl_prob is not None:
        if (model_pl_prob > 0.5) == (home_win_prob >= away_win_prob):
            home_cover_prob = model_pl_prob * 0.4 + home_cover_prob * 0.6
            away_cover_prob = 1 - home_cover_prob

    if home_win_prob >= away_win_prob:
        fav, fav_prob = home_team, home_cover_prob
        dog, dog_prob = away_team, 1 - home_cover_prob
    else:
        fav, fav_prob = away_team, away_cover_prob
        dog, dog_prob = home_team, 1 - away_cover_prob

    print(f"\n  PUCK LINE (-1.5)")
    print(f"    Model {fav} -1.5      : {fav_prob:.1%}")
    print(f"    Model {dog} +1.5      : {dog_prob:.1%}")

    if "pl_side" in lines:
        pl_fav_team = home_team if lines["pl_side"] == "HOME" else away_team
        pl_dog_team = away_team if lines["pl_side"] == "HOME" else home_team
        recs = []
        cover_probs = {home_team: home_cover_prob, away_team: away_cover_prob}

        if "pl_fav_odds" in lines:
            odds = lines["pl_fav_odds"]
            mp = cover_probs[pl_fav_team]
            bp = american_to_prob(odds)
            edge = mp - bp
            print(f"    Book {pl_fav_team} -1.5       : {bp:.1%}  ({odds:+d})  edge: {edge:+.1%}")
            recs.append((edge, f"BET {pl_fav_team} -1.5"))

        if "pl_dog_odds" in lines:
            odds = lines["pl_dog_odds"]
            mp = 1 - cover_probs[pl_fav_team]
            bp = american_to_prob(odds)
            edge = mp - bp
            print(f"    Book {pl_dog_team} +1.5       : {bp:.1%}  ({odds:+d})  edge: {edge:+.1%}")
            recs.append((edge, f"BET {pl_dog_team} +1.5"))

        if recs:
            best_edge, best_bet = max(recs)
            rec = best_bet if best_edge > 0.03 else "PASS (edge < 3%)"
            print(f"    Recommendation        : {rec}")

    print("\n" + "=" * 60)
    print("  DATA NOTES:")
    print("  - Regular-season version: all teams, gameTypeId=2 only")
    print("  - Playoff round, series score, elimination, and Game 7 logic removed")
    print("  - Old playoff-trained model files are skipped unless marked regular-season")
    print("  - Never bet more than you can afford to lose")
    print("=" * 60)


# ── MATCHUP PROMPT ────────────────────────────────────────────────────────────

def prompt_matchup(team_stats, goalie_stats, valid_teams):
    print("\n" + "=" * 60)
    print("  MATCHUP SETUP")
    print("=" * 60)
    print(f"\n  Teams: {', '.join(valid_teams)}\n")

    while True:
        home = input("  Home team (e.g. NYR): ").strip().upper()
        if home in valid_teams:
            break
        print(f"  ! Not found. Options: {', '.join(valid_teams)}")

    while True:
        away = input("  Away team (e.g. BOS): ").strip().upper()
        if away in valid_teams and away != home:
            break
        if away == home:
            print("  ! Away can't equal home.")
        else:
            print(f"  ! Not found. Options: {', '.join(valid_teams)}")

    print("\n  --- Goalie Selection ---")
    home_goalie = prompt_goalie("home", home, goalie_stats)
    away_goalie = prompt_goalie("away", away, goalie_stats)
    return home, away, home_goalie, away_goalie


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SEASON = CURRENT_SEASON

    models = None
    model_candidates = [
        os.path.join(os.path.dirname(__file__), "nhl_models_regular_season.pkl"),
        os.path.join(os.path.dirname(__file__), "nhl_models_regular_season(1).pkl"),
    ]
    model_path = next((p for p in model_candidates if os.path.exists(p)), None)
    if model_path:
        with open(model_path, "rb") as f:
            models = pickle.load(f)
        print(f"Loaded regular-season trained models from {os.path.basename(model_path)}")
    else:
        print("No regular-season trained models found — using rule-based predictions")
        print("Optional: train/save models as nhl_models_regular_season.pkl with model_context='regular_season'")

    print(f"\nLoading live regular-season data for season {SEASON}...")
    print("  [1/4] Team stats...")
    team_stats = get_team_stats(SEASON)
    pp_ok = (team_stats["pp_pct"] > 0).sum()
    print(f"        {len(team_stats)} teams  ({pp_ok} with PP/PK data)")

    print("  [2/4] Goalie stats...")
    goalie_stats = get_combined_goalie_stats(SEASON)
    print(f"        {len(goalie_stats)} goalies loaded")

    print("  [3/4] NHL teams...")
    teams = get_all_teams(team_stats)
    print(f"        {len(teams)} teams: {', '.join(teams)}")

    print("  [4/4] Game logs (regular season only)...")
    game_logs = get_all_teams_game_logs(teams, SEASON)
    if not game_logs.empty:
        print(f"        {len(game_logs)} regular-season records")
    else:
        print("        0 records")

    home, away, home_goalie, away_goalie = prompt_matchup(
        team_stats, goalie_stats, teams
    )
    game_ctx = prompt_game_context()
    lines = prompt_lines()
    features = build_matchup_features(
        home, away, team_stats, game_logs, game_ctx,
        home_goalie=home_goalie, away_goalie=away_goalie,
    )
    make_prediction(home, away, features, lines, models=models)
