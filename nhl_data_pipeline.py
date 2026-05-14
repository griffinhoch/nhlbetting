"""
NHL Playoff Prediction Model - Data Pipeline
=============================================
Run this script to get a matchup prediction with betting recommendation.

Current data sources (2025-26 season):
  - Team stats: NHL standings API (goals/game) + Stats REST API (PP%, PK%, shots)
  - Game logs:  Regular season + playoff game-by-game results
  - Goalies:    Regular season + playoff stats, weighted by games played

Limitations:
  - Rule-based weights, not trained on historical data
  - ~1 season of data; accuracy improves with more history
"""

import time
import pandas as pd
import requests

WEB_BASE   = "https://api-web.nhle.com/v1"
STATS_BASE = "https://api.nhle.com/stats/rest/en"
TIMEOUT    = 15
N_RECENT   = 15  # games of recent form to use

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
}


def normalize_abbrev(value):
    if isinstance(value, dict):
        return value.get("default", "")
    return str(value or "")


def get_json(url):
    resp = requests.get(url, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


# ── TEAM STATS ────────────────────────────────────────────────────────────────

def get_team_stats(season="20252026"):
    """
    Step 1: standings → abbreviations + goals per game (computed from totals)
    Step 2: REST API  → PP%, PK%, shots per game
    Returns one row per team.
    """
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
            "points":           entry.get("points", 0),
            "home_wins":        entry.get("homeWins", 0),
            "road_wins":        entry.get("roadWins", 0),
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
    return df


# ── PLAYOFF TEAMS ─────────────────────────────────────────────────────────────

def get_playoff_teams(season="20252026"):
    """Try multiple bracket endpoints; fall back to hardcoded 2026 teams."""
    year = str(season)[-4:]
    for bracket_id in (year, season):
        try:
            data = get_json(f"{WEB_BASE}/playoff-bracket/{bracket_id}")
            teams = _extract_abbrevs(data)
            if teams:
                return sorted(teams)
        except Exception as e:
            print(f"  ! Bracket/{bracket_id} failed: {e}")

    try:
        data = get_json(f"{WEB_BASE}/playoff-series/carousel/{season}/")
        teams = _extract_abbrevs(data)
        if teams:
            return sorted(teams)
    except Exception as e:
        print(f"  ! Carousel failed: {e}")

    print("  Using hardcoded 2026 playoff teams")
    return sorted([
        "ANA", "BOS", "BUF", "CAR", "COL", "DAL",
        "LAK", "MIN", "MTL", "OTT", "PHI", "PIT",
        "TBL", "UTA", "VGK", "WPG",
    ])


def _extract_abbrevs(payload):
    teams = set()
    def walk(v):
        if isinstance(v, dict):
            for key in ("abbrev", "teamAbbrev"):
                a = normalize_abbrev(v.get(key, ""))
                if 2 <= len(a) <= 3 and a != "TBD":
                    teams.add(a)
            for child in v.values():
                walk(child)
        elif isinstance(v, list):
            for child in v:
                walk(child)
    walk(payload)
    return teams


# ── GAME LOGS ─────────────────────────────────────────────────────────────────

def get_team_game_log(team, season="20252026", game_type=3):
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
        total = ts + os
        rows.append({
            "game_id":           game.get("id"),
            "date":              game.get("gameDate"),
            "game_type":         game_type,
            "team":              team,
            "opponent":          game.get(opp_key, {}).get("abbrev"),
            "is_home":           is_home,
            "team_score":        ts,
            "opp_score":         os,
            "total_goals":       total,
            "win":               int(ts > os),
            "margin":            ts - os,
            "covered_puck_line": int((ts - os) >= 1.5),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    return df


def get_all_teams_game_logs(teams, season="20252026"):
    """Pull both regular season (type 2) and playoff (type 3) logs."""
    frames = []
    for team in teams:
        for gtype in (2, 3):
            try:
                frames.append(get_team_game_log(team, season, gtype))
            except Exception as e:
                print(f"  ! {team} type {gtype}: {e}")
            time.sleep(0.15)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["team", "date"]).reset_index(drop=True)


# ── GOALIE STATS ──────────────────────────────────────────────────────────────

def _fetch_goalie_stats(season, game_type, min_games):
    url = (
        f"{STATS_BASE}/goalie/summary"
        f"?cayenneExp=seasonId={season}%20and%20gameTypeId={game_type}"
        f"&limit=100&sort=wins&dir=desc"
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
            "save_pct":  g.get("savePct", 0),
            "gaa":       g.get("goalsAgainstAverage", 0),
            "shutouts":  g.get("shutouts", 0),
        })
    return pd.DataFrame(rows)


def get_combined_goalie_stats(season="20252026"):
    """
    Merge regular season (min 10 GP) + playoff (min 1 GP) stats.
    Weight save% and GAA by games played so playoff performance
    matters more as the sample grows.
    """
    frames = [
        _fetch_goalie_stats(season, game_type=2, min_games=10),
        _fetch_goalie_stats(season, game_type=3, min_games=1),
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()

    raw = pd.concat(frames, ignore_index=True)
    rows = []
    for _, grp in raw.groupby(["player_id", "name", "team"], dropna=False):
        total_gp   = grp["gp"].sum()
        reg        = grp[grp["game_type"] == 2]
        po         = grp[grp["game_type"] == 3]
        sv_wtd     = (grp["save_pct"] * grp["gp"]).sum() / total_gp if total_gp else 0
        gaa_wtd    = (grp["gaa"]      * grp["gp"]).sum() / total_gp if total_gp else 0
        rows.append({
            "player_id":  grp["player_id"].iloc[0],
            "name":       grp["name"].iloc[0],
            "team":       grp["team"].iloc[0],
            "gp":         total_gp,
            "regular_gp": reg["gp"].sum() if not reg.empty else 0,
            "playoff_gp": po["gp"].sum()  if not po.empty  else 0,
            "wins":       grp["wins"].sum(),
            "save_pct":   round(sv_wtd, 4),
            "gaa":        round(gaa_wtd, 3),
            "shutouts":   grp["shutouts"].sum(),
        })
    return (
        pd.DataFrame(rows)
        .sort_values(["team", "gp"], ascending=[True, False])
        .reset_index(drop=True)
    )


def _team_goalies(team, goalie_stats):
    mask = goalie_stats["team"].str.contains(team, na=False, regex=False)
    return goalie_stats[mask].sort_values("gp", ascending=False).reset_index(drop=True)


def _search_goalie(query, goalie_stats):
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
            po = row.get("playoff_gp", 0)
            print(f"    [{i+1}] {row['name']:<25} SV%: {row['save_pct']:.3f}  "
                  f"GAA: {row['gaa']:.2f}  GP: {row['gp']}  (PO: {po})")

    user = input(f"\n  {label.capitalize()} starter (name, number, or Enter for default): ").strip()

    if not user:
        if not goalies.empty:
            g = goalies.iloc[0]
            print(f"  → Using {g['name']} (SV%: {g['save_pct']:.3f}, GAA: {g['gaa']:.2f})")
            return g.to_dict()
        return None

    if user.isdigit():
        idx = int(user) - 1
        if 0 <= idx < len(goalies):
            g = goalies.iloc[idx]
            print(f"  → Selected {g['name']} (SV%: {g['save_pct']:.3f}, GAA: {g['gaa']:.2f})")
            return g.to_dict()

    g = _search_goalie(user, goalie_stats)
    if g is not None:
        print(f"  → Found {g['name']} (SV%: {g['save_pct']:.3f}, GAA: {g['gaa']:.2f})")
        return g.to_dict()

    print(f"  ! Not found — skipping goalie stats for {team}")
    return None


# ── FEATURE BUILDER ───────────────────────────────────────────────────────────

def build_matchup_features(home_team, away_team, team_stats, game_logs,
                            home_goalie=None, away_goalie=None):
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

        team_logs = game_logs[game_logs["team"] == team].sort_values("date")

        # Recent form (last N_RECENT games, all types)
        recent = team_logs.tail(N_RECENT)
        if not recent.empty:
            features[f"{prefix}_recent_gf"]      = recent["team_score"].mean()
            features[f"{prefix}_recent_ga"]      = recent["opp_score"].mean()
            features[f"{prefix}_recent_total"]   = recent["total_goals"].mean()
            features[f"{prefix}_recent_win_pct"] = recent["win"].mean()
            features[f"{prefix}_recent_margin"]  = recent["margin"].mean()

        # Playoff-only form
        po_logs = team_logs[team_logs["game_type"] == 3].tail(N_RECENT)
        if not po_logs.empty:
            features[f"{prefix}_playoff_gf"]      = po_logs["team_score"].mean()
            features[f"{prefix}_playoff_ga"]      = po_logs["opp_score"].mean()
            features[f"{prefix}_playoff_total"]   = po_logs["total_goals"].mean()
            features[f"{prefix}_playoff_win_pct"] = po_logs["win"].mean()
            features[f"{prefix}_playoff_margin"]  = po_logs["margin"].mean()
            features[f"{prefix}_playoff_games"]   = len(po_logs)

    # Goalie features
    for prefix, goalie in [("home", home_goalie), ("away", away_goalie)]:
        if goalie:
            features[f"{prefix}_goalie_sv_pct"] = goalie.get("save_pct", 0)
            features[f"{prefix}_goalie_gaa"]    = goalie.get("gaa", 0)

    hgf = features.get("home_gf_pg", 0)
    aga = features.get("away_ga_pg", 0)
    agf = features.get("away_gf_pg", 0)
    hga = features.get("home_ga_pg", 0)

    # Season implied total: average each team's offense vs opponent's defense
    features["implied_total_season"] = ((hgf + aga) / 2) + ((agf + hga) / 2)
    features["home_offense_vs_away_defense"] = hgf - aga
    features["away_offense_vs_home_defense"] = agf - hga
    features["home_advantage"]               = hgf - agf

    # Recent implied total
    if all(k in features for k in ("home_recent_gf", "away_recent_gf",
                                    "home_recent_ga", "away_recent_ga")):
        features["implied_total_recent"] = (
            (features["home_recent_gf"] + features["away_recent_ga"]) / 2 +
            (features["away_recent_gf"] + features["home_recent_ga"]) / 2
        )

    # Playoff implied total
    if all(k in features for k in ("home_playoff_gf", "away_playoff_gf",
                                    "home_playoff_ga", "away_playoff_ga")):
        features["implied_total_playoffs"] = (
            (features["home_playoff_gf"] + features["away_playoff_ga"]) / 2 +
            (features["away_playoff_gf"] + features["home_playoff_ga"]) / 2
        )

    # Head-to-head (this season)
    h2h = game_logs[
        (game_logs["team"] == home_team) &
        (game_logs["opponent"] == away_team)
    ].sort_values("date")
    if not h2h.empty:
        features["h2h_games"]          = len(h2h)
        features["h2h_total"]          = h2h["total_goals"].mean()
        features["h2h_home_win_pct"]   = h2h["win"].mean()
        features["h2h_home_margin"]    = h2h["margin"].mean()

    return features


# ── BETTING LINES ─────────────────────────────────────────────────────────────

def american_to_prob(odds):
    if odds < 0:
        return (-odds) / (-odds + 100)
    return 100 / (odds + 100)


def remove_vig(home_odds, away_odds):
    """Strip the sportsbook overround so probabilities sum to 1.0."""
    h = american_to_prob(home_odds)
    a = american_to_prob(away_odds)
    total = h + a
    return h / total, a / total


def prompt_lines():
    print("\n" + "=" * 60)
    print("  BETTING LINES  (press Enter to skip any)")
    print("=" * 60)
    lines = {}

    raw = input("\n  Over/Under total (e.g. 5.5): ").strip()
    if raw:
        try:
            lines["total"] = float(raw)
        except ValueError:
            print("  ! Invalid — skipping")

    rh = input("  Home moneyline (e.g. -150): ").strip()
    ra = input("  Away moneyline (e.g. +130): ").strip()
    if rh and ra:
        try:
            lines["ml_home"] = int(rh)
            lines["ml_away"] = int(ra)
        except ValueError:
            print("  ! Invalid moneyline — skipping")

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
            print("  ! Invalid puck line odds — skipping")

    return lines


# ── PREDICTION ENGINE ─────────────────────────────────────────────────────────

def make_prediction(home_team, away_team, features, lines):
    print("\n" + "=" * 60)
    print(f"  PREDICTION: {home_team} (home) vs {away_team} (away)")
    print("=" * 60)

    LEAGUE_AVG_SV = 0.905

    # ── TOTALS ───────────────────────────────────────────────────────────────
    # Playoffs historically score ~0.35 goals/game less than regular season
    playoff_adj = -0.35

    # Goalie suppression: each 0.010 SV% above average removes ~0.3 goals
    goalie_adj = sum(
        (LEAGUE_AVG_SV - features.get(f"{p}_goalie_sv_pct", LEAGUE_AVG_SV)) * 30
        for p in ("home", "away")
    )

    # Weighted blend: season 45%, recent 35%, playoff 15%, h2h 5%
    sources = [
        ("implied_total_season",   0.45),
        ("implied_total_recent",   0.35),
        ("implied_total_playoffs", 0.15),
        ("h2h_total",              0.05),
    ]
    active = [(features[k], w) for k, w in sources if features.get(k, 0) > 0]
    if active:
        w_total = sum(w for _, w in active)
        predicted_total = sum(v * w for v, w in active) / w_total + playoff_adj + goalie_adj
    else:
        predicted_total = 5.5 + playoff_adj + goalie_adj  # fallback

    print(f"\n  TOTALS")
    print(f"    Predicted total goals : {predicted_total:.2f}")
    for label, key in [("Season proj", "implied_total_season"),
                        ("Recent proj", "implied_total_recent"),
                        ("Playoff proj", "implied_total_playoffs"),
                        ("H2H avg", "h2h_total")]:
        if features.get(key, 0) > 0:
            games = f"  ({int(features['h2h_games'])} games)" if key == "h2h_total" else ""
            print(f"    {label:<14}        : {features[key]:.2f}{games}")
    print(f"    Goalie adj            : {goalie_adj:+.2f}  |  Playoff adj: {playoff_adj:+.2f}")

    if "total" in lines:
        book = lines["total"]
        edge = predicted_total - book
        print(f"    Book line             : {book}")
        print(f"    Edge                  : {edge:+.2f} goals")
        if abs(edge) < 0.25:
            rec = "PASS (too close)"
        elif edge > 0:
            rec = f"OVER {book}"
        else:
            rec = f"UNDER {book}"
        print(f"    Recommendation        : {rec}")

    # ── MONEYLINE ────────────────────────────────────────────────────────────
    home_edge = (
          features.get("home_goal_diff", 0)               * 0.15
        + features.get("home_offense_vs_away_defense", 0) * 0.10
        + features.get("home_recent_margin", 0)           * 0.10
        + features.get("home_recent_win_pct", 0.5)        * 0.20
        - features.get("away_recent_win_pct", 0.5)        * 0.20
        + features.get("home_playoff_margin", 0)          * 0.05
        - features.get("away_playoff_margin", 0)          * 0.05
        + features.get("h2h_home_margin", 0)              * 0.03
        + (features.get("home_goalie_sv_pct", LEAGUE_AVG_SV) - LEAGUE_AVG_SV) * 5
        - (features.get("away_goalie_sv_pct", LEAGUE_AVG_SV) - LEAGUE_AVG_SV) * 5
        + 0.03  # home ice
    )
    home_win_prob = min(0.75, max(0.25, 0.50 + home_edge))
    away_win_prob = 1 - home_win_prob

    print(f"\n  MONEYLINE")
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
    # Favorites cover -1.5 roughly (win_prob - 0.15) of the time in playoffs
    if home_win_prob >= 0.55:
        fav, fav_prob = home_team, max(0.30, home_win_prob - 0.15)
        dog, dog_prob = away_team, 1 - fav_prob
    elif away_win_prob >= 0.55:
        fav, fav_prob = away_team, max(0.30, away_win_prob - 0.15)
        dog, dog_prob = home_team, 1 - fav_prob
    else:
        fav, fav_prob = home_team, 0.40
        dog, dog_prob = away_team, 0.60

    print(f"\n  PUCK LINE (-1.5)")
    print(f"    Model favorite        : {fav}  ({fav_prob:.1%} to cover -1.5)")
    print(f"    Model underdog        : {dog}  ({dog_prob:.1%} to cover +1.5)")

    if "pl_side" in lines:
        pl_fav  = home_team if lines["pl_side"] == "HOME" else away_team
        pl_dog  = away_team if lines["pl_side"] == "HOME" else home_team
        recs    = []

        if "pl_fav_odds" in lines:
            odds       = lines["pl_fav_odds"]
            model_prob = fav_prob if pl_fav == fav else dog_prob
            book_prob  = american_to_prob(odds)
            edge       = model_prob - book_prob
            print(f"    Book {pl_fav} -1.5       : {book_prob:.1%}  ({odds:+d})  edge: {edge:+.1%}")
            recs.append((edge, f"BET {pl_fav} -1.5"))

        if "pl_dog_odds" in lines:
            odds       = lines["pl_dog_odds"]
            model_prob = dog_prob if pl_dog == dog else fav_prob
            book_prob  = american_to_prob(odds)
            edge       = model_prob - book_prob
            print(f"    Book {pl_dog} +1.5       : {book_prob:.1%}  ({odds:+d})  edge: {edge:+.1%}")
            recs.append((edge, f"BET {pl_dog} +1.5"))

        if recs:
            best_edge, best_bet = max(recs)
            if best_edge > 0.03:
                print(f"    Recommendation        : {best_bet}")
            else:
                print(f"    Recommendation        : PASS (edge < 3%)")

    print("\n" + "=" * 60)
    print("  NOTE: Rule-based model — not trained on historical data.")
    print("  Treat as one input among many, not a guaranteed edge.")
    print("=" * 60)


# ── MATCHUP PROMPT ────────────────────────────────────────────────────────────

def prompt_matchup(team_stats, goalie_stats, valid_teams):
    print("\n" + "=" * 60)
    print("  MATCHUP SETUP")
    print("=" * 60)
    print(f"\n  Teams: {', '.join(valid_teams)}\n")

    while True:
        home = input("  Home team (e.g. MTL): ").strip().upper()
        if home in valid_teams:
            break
        print(f"  ! Not found. Options: {', '.join(valid_teams)}")

    while True:
        away = input("  Away team (e.g. BUF): ").strip().upper()
        if away in valid_teams and away != home:
            break
        if away == home:
            print("  ! Away can't equal home.")
        else:
            print(f"  ! Not found.")

    print("\n  --- Goalie Selection ---")
    home_goalie = prompt_goalie("home", home, goalie_stats)
    away_goalie = prompt_goalie("away", away, goalie_stats)
    return home, away, home_goalie, away_goalie


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SEASON = "20252026"

    print("Loading data...")

    print("  [1/4] Team stats...")
    team_stats = get_team_stats(SEASON)
    pp_populated = (team_stats["pp_pct"] > 0).sum()
    print(f"        {len(team_stats)} teams loaded, {pp_populated} with PP/PK data")

    print("  [2/4] Goalie stats (regular season + playoffs)...")
    goalie_stats = get_combined_goalie_stats(SEASON)
    print(f"        {len(goalie_stats)} goalies loaded")

    print("  [3/4] Detecting playoff teams...")
    playoff_teams = get_playoff_teams(SEASON)
    print(f"        {len(playoff_teams)} teams: {', '.join(playoff_teams)}")

    print("  [4/4] Game logs (regular season + playoffs for all playoff teams)...")
    game_logs = get_all_teams_game_logs(playoff_teams, SEASON)
    if not game_logs.empty:
        counts = game_logs["game_type"].value_counts().to_dict()
        print(f"        {len(game_logs)} records  "
              f"({counts.get(2,0)} regular season, {counts.get(3,0)} playoff)")
    else:
        print("        0 records loaded")

    home, away, home_goalie, away_goalie = prompt_matchup(
        team_stats, goalie_stats, playoff_teams
    )
    lines = prompt_lines()
    features = build_matchup_features(
        home, away, team_stats, game_logs,
        home_goalie=home_goalie, away_goalie=away_goalie,
    )
    make_prediction(home, away, features, lines)