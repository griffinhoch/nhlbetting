"""
NHL Playoff Prediction Model - Data Pipeline
Run this script to get a matchup prediction with betting recommendation.
"""

import requests
import pandas as pd
import time

WEB_BASE   = "https://api-web.nhle.com/v1"
STATS_BASE = "https://api.nhle.com/stats/rest/en"
REQUEST_TIMEOUT = 15
RECENT_GAMES = 15

# Full name → abbreviation map for matching between APIs
TEAM_NAME_TO_ABBREV = {
    "Boston Bruins": "BOS", "Buffalo Sabres": "BUF", "Detroit Red Wings": "DET",
    "Florida Panthers": "FLA", "Montréal Canadiens": "MTL", "Montreal Canadiens": "MTL", "Ottawa Senators": "OTT",
    "Tampa Bay Lightning": "TBL", "Toronto Maple Leafs": "TOR",
    "Carolina Hurricanes": "CAR", "Columbus Blue Jackets": "CBJ",
    "New Jersey Devils": "NJD", "New York Islanders": "NYI",
    "New York Rangers": "NYR", "Philadelphia Flyers": "PHI",
    "Pittsburgh Penguins": "PIT", "Washington Capitals": "WSH",
    "Chicago Blackhawks": "CHI", "Colorado Avalanche": "COL",
    "Dallas Stars": "DAL", "Minnesota Wild": "MIN",
    "Nashville Predators": "NSH", "St. Louis Blues": "STL",
    "Winnipeg Jets": "WPG", "Utah Hockey Club": "UTA", "Utah Mammoth": "UTA",
    "Anaheim Ducks": "ANA", "Calgary Flames": "CGY",
    "Edmonton Oilers": "EDM", "Los Angeles Kings": "LAK",
    "San Jose Sharks": "SJS", "Seattle Kraken": "SEA",
    "Vancouver Canucks": "VAN", "Vegas Golden Knights": "VGK",
}


def normalize_abbrev(value):
    """Return a plain team abbreviation from NHL API string/dict fields."""
    if isinstance(value, dict):
        return value.get("default", "")
    return str(value or "")


def get_json(url):
    resp = requests.get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


# ── TEAM STATS (via standings for abbrev + REST for per-game stats) ───────────

def get_team_stats(season="20252026"):
    """
    Combines standings (for abbreviations) with REST API (for per-game stats).
    Returns one row per team keyed by abbreviation.
    """
    # Step 1: standings → get abbreviations + basic win/loss
    standings_url = f"{WEB_BASE}/standings/now"
    standings_data = get_json(standings_url)
    standings = {}
    for entry in standings_data.get("standings", []):
        abbrev = normalize_abbrev(entry.get("teamAbbrev"))
        if not abbrev:
            continue
        gp = entry.get("gamesPlayed", 0)
        standings[abbrev] = {
            "team":    abbrev,
            "gp":      gp,
            "wins":    entry.get("wins", 0),
            "losses":  entry.get("losses", 0),
            "points":  entry.get("points", 0),
            "home_wins": entry.get("homeWins", 0),
            "road_wins": entry.get("roadWins", 0),
            # Compute per-game from totals
            "goals_for_pg":     round(entry.get("goalFor", 0) / gp, 4) if gp else 0,
            "goals_against_pg": round(entry.get("goalAgainst", 0) / gp, 4) if gp else 0,
        }

    # Step 2: REST API → get PP%, PK%, shots
    rest_url = (
        f"{STATS_BASE}/team/summary"
        f"?cayenneExp=seasonId={season}%20and%20gameTypeId=2"
        f"&limit=40&sort=points&dir=desc"
    )
    rest_data = get_json(rest_url).get("data", [])

    for t in rest_data:
        # Try abbreviation field first, fall back to name lookup.
        abbrev = normalize_abbrev(t.get("teamAbbrevs") or t.get("teamAbbrev"))
        if not abbrev:
            full_name = t.get("teamFullName", "")
            abbrev = TEAM_NAME_TO_ABBREV.get(full_name, "")
        if abbrev and abbrev in standings:
            standings[abbrev].update({
                "pp_pct":           t.get("powerPlayPct", 0),
                "pk_pct":           t.get("penaltyKillPct", 0),
                "shots_for_pg":     t.get("shotsForPerGame", 0),
                "shots_against_pg": t.get("shotsAgainstPerGame", 0),
            })

    df = pd.DataFrame(list(standings.values()))
    df["goal_diff_pg"] = df["goals_for_pg"] - df["goals_against_pg"]
    # Fill any missing columns with 0
    for col in ["pp_pct", "pk_pct", "shots_for_pg", "shots_against_pg"]:
        if col not in df.columns:
            df[col] = 0
        else:
            df[col] = df[col].fillna(0)
    return df


# ── PLAYOFF TEAMS ─────────────────────────────────────────────────────────────

def get_playoff_teams(season="20252026"):
    # The bracket endpoint uses the playoff year (e.g. 2026), not seasonId.
    playoff_year = str(season)[-4:] if len(str(season)) == 8 else str(season)
    for bracket_id in (playoff_year, str(season)):
        try:
            url = f"{WEB_BASE}/playoff-bracket/{bracket_id}"
            data = get_json(url)
            teams = extract_playoff_abbrevs(data)
            if teams:
                return sorted(teams)
        except Exception as e:
            print(f"  ⚠ Bracket fetch failed for {bracket_id}: {e}")

    try:
        url = f"{WEB_BASE}/playoff-series/carousel/{season}/"
        data = get_json(url)
        teams = extract_playoff_abbrevs(data)
        if teams:
            return sorted(teams)
    except Exception as e:
        print(f"  ⚠ Series carousel fetch failed: {e}")

    print("  Using fallback 2026 playoff teams")
    return sorted([
        "ANA", "BOS", "BUF", "CAR", "COL", "DAL", "EDM", "LAK",
        "MIN", "MTL", "OTT", "PHI", "PIT", "TBL", "UTA", "VGK",
    ])


def extract_playoff_abbrevs(payload):
    teams = set()

    def walk(value):
        if isinstance(value, dict):
            for key in ("abbrev", "teamAbbrev"):
                abbrev = normalize_abbrev(value.get(key))
                if 2 <= len(abbrev) <= 3 and abbrev != "TBD":
                    teams.add(abbrev)
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(payload)
    return teams


# ── GAME LOGS ─────────────────────────────────────────────────────────────────

def get_team_game_log(team, season="20252026", game_type=3):
    url = f"{WEB_BASE}/club-schedule-season/{team}/{season}"
    rows = []
    for game in get_json(url).get("games", []):
        if game.get("gameType") != game_type:
            continue
        is_home  = game.get("homeTeam", {}).get("abbrev") == team
        opp_key  = "awayTeam" if is_home else "homeTeam"
        team_key = "homeTeam" if is_home else "awayTeam"
        ts = game.get(team_key, {}).get("score")
        os = game.get(opp_key,  {}).get("score")
        total = (ts + os) if (ts is not None and os is not None) else None
        if total is None:
            continue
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
            "win":               int(ts > os) if total is not None else None,
            "margin":            (ts - os)    if total is not None else None,
            "covered_puck_line": int((ts - os) >= 1.5) if total is not None else None,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    return df


def get_all_teams_game_logs(teams, season="20252026", game_types=(2, 3)):
    frames = []
    for team in teams:
        for game_type in game_types:
            try:
                frames.append(get_team_game_log(team, season, game_type))
            except Exception as e:
                print(f"  ⚠ {team} gameType {game_type}: {e}")
            time.sleep(0.15)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["team", "date", "game_id"]).reset_index(drop=True)


# ── GOALIE STATS ──────────────────────────────────────────────────────────────

def get_goalie_stats(season="20252026", game_type=2, min_games=10):
    url = (
        f"{STATS_BASE}/goalie/summary"
        f"?cayenneExp=seasonId={season}%20and%20gameTypeId={game_type}"
        f"&limit=100&sort=wins&dir=desc"
    )
    rows = []
    for g in get_json(url).get("data", []):
        if g.get("gamesPlayed", 0) < min_games:
            continue
        raw_team = normalize_abbrev(g.get("teamAbbrevs"))
        # If still blank, look up via full name
        if not raw_team:
            full = g.get("teamFullName", "")
            raw_team = TEAM_NAME_TO_ABBREV.get(full, "")
        rows.append({
            "player_id": g.get("playerId"),
            "name":      g.get("goalieFullName", ""),
            "team":      raw_team,
            "game_type": game_type,
            "gp":        g.get("gamesPlayed", 0),
            "wins":      g.get("wins", 0),
            "save_pct":  g.get("savePct", 0),
            "gaa":       g.get("goalsAgainstAverage", 0),
            "shutouts":  g.get("shutouts", 0),
        })
    return pd.DataFrame(rows).reset_index(drop=True)


def get_combined_goalie_stats(season="20252026"):
    frames = [
        get_goalie_stats(season, game_type=2, min_games=10),
        get_goalie_stats(season, game_type=3, min_games=1),
    ]
    frames = [df for df in frames if not df.empty]
    if not frames:
        return pd.DataFrame()

    raw = pd.concat(frames, ignore_index=True)
    rows = []
    for _, group in raw.groupby(["player_id", "name", "team"], dropna=False):
        regular = group[group["game_type"] == 2]
        playoffs = group[group["game_type"] == 3]
        total_gp = group["gp"].sum()
        weighted_sv = (group["save_pct"] * group["gp"]).sum() / total_gp if total_gp else 0
        weighted_gaa = (group["gaa"] * group["gp"]).sum() / total_gp if total_gp else 0
        rows.append({
            "player_id": group["player_id"].iloc[0],
            "name": group["name"].iloc[0],
            "team": group["team"].iloc[0],
            "gp": total_gp,
            "regular_gp": regular["gp"].sum() if not regular.empty else 0,
            "playoff_gp": playoffs["gp"].sum() if not playoffs.empty else 0,
            "wins": group["wins"].sum(),
            "save_pct": weighted_sv,
            "gaa": weighted_gaa,
            "shutouts": group["shutouts"].sum(),
        })
    return pd.DataFrame(rows).sort_values(["team", "gp"], ascending=[True, False]).reset_index(drop=True)


def search_goalie(name_query, goalie_stats):
    q = name_query.strip().lower()
    if not q or goalie_stats.empty or "name" not in goalie_stats:
        return None
    mask = goalie_stats["name"].str.lower().str.contains(q, na=False, regex=False)
    matches = goalie_stats[mask]
    return matches.sort_values("gp", ascending=False).iloc[0] if not matches.empty else None


def get_team_goalies(team, goalie_stats):
    if goalie_stats.empty or "team" not in goalie_stats:
        return pd.DataFrame()
    mask = goalie_stats["team"].str.contains(team, na=False, regex=False)
    return goalie_stats[mask].sort_values("gp", ascending=False).reset_index(drop=True)


def prompt_goalie(label, team, goalie_stats):
    team_goalies = get_team_goalies(team, goalie_stats)
    print(f"\n  Known goalies for {team}:")
    if team_goalies.empty:
        print("    (none found in dataset)")
    else:
        for i, row in team_goalies.iterrows():
            playoff_gp = row.get("playoff_gp", 0)
            print(f"    [{i+1}] {row['name']:<25} SV%: {row['save_pct']:.3f}  GAA: {row['gaa']:.2f}  GP: {row['gp']}  PO GP: {playoff_gp}")

    user_input = input(
        f"\n  Enter {label} starter (name, number, or Enter for default): "
    ).strip()

    if user_input == "":
        if not team_goalies.empty:
            g = team_goalies.iloc[0]
            print(f"  → Using {g['name']} (SV%: {g['save_pct']:.3f}, GAA: {g['gaa']:.2f})")
            return g.to_dict()
        return None
    if user_input.isdigit():
        idx = int(user_input) - 1
        if 0 <= idx < len(team_goalies):
            g = team_goalies.iloc[idx]
            print(f"  → Selected {g['name']} (SV%: {g['save_pct']:.3f}, GAA: {g['gaa']:.2f})")
            return g.to_dict()
    g = search_goalie(user_input, goalie_stats)
    if g is not None:
        print(f"  → Found {g['name']} (SV%: {g['save_pct']:.3f}, GAA: {g['gaa']:.2f})")
        return g.to_dict()
    print(f"  ⚠ Not found — skipping goalie stats for {team}")
    return None


# ── FEATURE BUILDER ───────────────────────────────────────────────────────────

def build_matchup_features(home_team, away_team, team_stats, game_logs,
                            home_goalie=None, away_goalie=None, n_recent=RECENT_GAMES):
    features = {}
    for prefix, team in [("home", home_team), ("away", away_team)]:
        row = team_stats[team_stats["team"] == team]
        if row.empty:
            print(f"  ⚠ No season stats for {team}")
            continue
        row = row.iloc[0]
        features[f"{prefix}_gf_pg"]      = row.get("goals_for_pg", 0)
        features[f"{prefix}_ga_pg"]      = row.get("goals_against_pg", 0)
        features[f"{prefix}_pp_pct"]     = row.get("pp_pct", 0)
        features[f"{prefix}_pk_pct"]     = row.get("pk_pct", 0)
        features[f"{prefix}_goal_diff"]  = row.get("goal_diff_pg", 0)
        features[f"{prefix}_shots_pg"]   = row.get("shots_for_pg", 0)
        features[f"{prefix}_sa_pg"]      = row.get("shots_against_pg", 0)

        team_logs = game_logs[game_logs["team"] == team].sort_values("date")
        logs = team_logs.tail(n_recent)
        if not logs.empty:
            features[f"{prefix}_recent_gf"]      = logs["team_score"].mean()
            features[f"{prefix}_recent_ga"]      = logs["opp_score"].mean()
            features[f"{prefix}_recent_total"]   = logs["total_goals"].mean()
            features[f"{prefix}_recent_win_pct"] = logs["win"].mean()
            features[f"{prefix}_recent_margin"]  = logs["margin"].mean()
            features[f"{prefix}_recent_games"]   = len(logs)

        playoff_logs = team_logs[team_logs["game_type"] == 3].tail(n_recent)
        if not playoff_logs.empty:
            features[f"{prefix}_playoff_gf"]      = playoff_logs["team_score"].mean()
            features[f"{prefix}_playoff_ga"]      = playoff_logs["opp_score"].mean()
            features[f"{prefix}_playoff_total"]   = playoff_logs["total_goals"].mean()
            features[f"{prefix}_playoff_win_pct"] = playoff_logs["win"].mean()
            features[f"{prefix}_playoff_margin"]  = playoff_logs["margin"].mean()
            features[f"{prefix}_playoff_games"]   = len(playoff_logs)

    for prefix, goalie in [("home", home_goalie), ("away", away_goalie)]:
        if goalie is not None:
            features[f"{prefix}_goalie_sv_pct"] = goalie.get("save_pct", 0)
            features[f"{prefix}_goalie_gaa"]    = goalie.get("gaa", 0)

    hgf = features.get("home_gf_pg", 0)
    aga = features.get("away_ga_pg", 0)
    agf = features.get("away_gf_pg", 0)
    hga = features.get("home_ga_pg", 0)

    features["implied_total_season"] = ((hgf + aga) / 2) + ((agf + hga) / 2)
    features["home_offense_vs_away_defense"] = hgf - aga
    features["away_offense_vs_home_defense"] = agf - hga
    recent_keys = {
        "home_recent_gf", "home_recent_ga", "away_recent_gf", "away_recent_ga"
    }
    if recent_keys.issubset(features):
        home_recent_proj = (features["home_recent_gf"] + features["away_recent_ga"]) / 2
        away_recent_proj = (features["away_recent_gf"] + features["home_recent_ga"]) / 2
        features["implied_total_recent"] = home_recent_proj + away_recent_proj
    else:
        features["implied_total_recent"] = 0

    playoff_keys = {
        "home_playoff_gf", "home_playoff_ga", "away_playoff_gf", "away_playoff_ga"
    }
    if playoff_keys.issubset(features):
        home_playoff_proj = (features["home_playoff_gf"] + features["away_playoff_ga"]) / 2
        away_playoff_proj = (features["away_playoff_gf"] + features["home_playoff_ga"]) / 2
        features["implied_total_playoffs"] = home_playoff_proj + away_playoff_proj
    else:
        features["implied_total_playoffs"] = 0

    h2h = game_logs[
        (game_logs["team"] == home_team) & (game_logs["opponent"] == away_team)
    ].sort_values("date")
    if not h2h.empty:
        features["h2h_games"] = len(h2h)
        features["h2h_home_team_gf"] = h2h["team_score"].mean()
        features["h2h_home_team_ga"] = h2h["opp_score"].mean()
        features["h2h_total"] = h2h["total_goals"].mean()
        features["h2h_home_team_win_pct"] = h2h["win"].mean()
        features["h2h_home_team_margin"] = h2h["margin"].mean()
    else:
        features["h2h_games"] = 0

    features["home_advantage"] = hgf - agf
    return features


# ── BETTING LINE PROMPTS ──────────────────────────────────────────────────────

def american_to_prob(odds):
    """Convert American odds to implied win probability."""
    if odds == 0:
        raise ValueError("American odds cannot be 0")
    if odds < 0:
        return (-odds) / (-odds + 100)
    else:
        return 100 / (odds + 100)


def prompt_lines():
    """Ask user for over/under, moneyline, and puck line."""
    print("\n" + "=" * 60)
    print("  BETTING LINES  (press Enter to skip any)")
    print("=" * 60)

    lines = {}

    # Over/Under
    raw = input("\n  Over/Under total (e.g. 5.5): ").strip()
    if raw:
        try:
            lines["total"] = float(raw)
        except ValueError:
            print("  ⚠ Invalid — skipping total")

    # Moneyline
    raw_home = input("  Home team moneyline (e.g. -150 or +130): ").strip()
    raw_away = input("  Away team moneyline (e.g. +130 or -150): ").strip()
    if raw_home and raw_away:
        try:
            lines["ml_home"] = int(raw_home)
            lines["ml_away"] = int(raw_away)
            if lines["ml_home"] == 0 or lines["ml_away"] == 0:
                raise ValueError
        except ValueError:
            lines.pop("ml_home", None)
            lines.pop("ml_away", None)
            print("  ⚠ Invalid moneyline — skipping")

    # Puck line (spread)
    raw_spread = input("  Puck line favorite (enter home or away): ").strip().upper()
    raw_fav_odds = input("  Favorite -1.5 odds (e.g. +115): ").strip()
    raw_dog_odds = input("  Underdog +1.5 odds (e.g. -135): ").strip()
    if raw_spread in ("HOME", "AWAY") and (raw_fav_odds or raw_dog_odds):
        try:
            lines["pl_favorite"] = raw_spread
            if raw_fav_odds:
                lines["pl_fav_odds"] = int(raw_fav_odds)
            if raw_dog_odds:
                lines["pl_dog_odds"] = int(raw_dog_odds)
            if lines.get("pl_fav_odds") == 0 or lines.get("pl_dog_odds") == 0:
                raise ValueError
        except ValueError:
            lines.pop("pl_favorite", None)
            lines.pop("pl_fav_odds", None)
            lines.pop("pl_dog_odds", None)
            print("  ⚠ Invalid puck line — skipping")

    return lines


# ── PREDICTION ENGINE ─────────────────────────────────────────────────────────

def make_prediction(home_team, away_team, features, lines):
    """
    Rule-based prediction using feature differentials.
    (Replace with trained ML model once you have historical data.)
    """
    print("\n" + "=" * 60)
    print(f"  PREDICTION: {home_team} vs {away_team}")
    print("=" * 60)

    # ── TOTALS ──────────────────────────────────────────────────────────────
    implied_season = features.get("implied_total_season", 0)
    implied_recent = features.get("implied_total_recent", 0)
    implied_playoffs = features.get("implied_total_playoffs", 0)
    h2h_total = features.get("h2h_total", 0)

    # Adjust downward for playoffs (historically ~0.3-0.4 goals lower than RS)
    playoff_adj = -0.35

    # Goalie adjustment: every 0.010 above league-avg SV% (~.905) suppresses ~0.3 goals
    league_avg_sv = 0.905
    goalie_adj = 0.0
    for prefix in ("home", "away"):
        sv = features.get(f"{prefix}_goalie_sv_pct", league_avg_sv)
        goalie_adj += (league_avg_sv - sv) * 30  # rough scaling

    total_inputs = [
        (implied_season, 0.45),
        (implied_recent, 0.35),
        (implied_playoffs, 0.15),
        (h2h_total, 0.05),
    ]
    active_total_inputs = [(value, weight) for value, weight in total_inputs if value > 0]
    if active_total_inputs:
        weight_sum = sum(weight for _, weight in active_total_inputs)
        predicted_total = (
            sum(value * weight for value, weight in active_total_inputs) / weight_sum
        ) + playoff_adj + goalie_adj
    else:
        predicted_total = playoff_adj + goalie_adj

    print(f"\n  TOTALS")
    print(f"    Predicted total goals : {predicted_total:.2f}")
    print(f"    Season projection     : {implied_season:.2f}")
    if implied_recent:
        print(f"    Recent projection     : {implied_recent:.2f}")
    if implied_playoffs:
        print(f"    Playoff projection    : {implied_playoffs:.2f}")
    if h2h_total:
        print(f"    Head-to-head total    : {h2h_total:.2f} ({features['h2h_games']} games)")
    if "total" in lines:
        book_total = lines["total"]
        edge = predicted_total - book_total
        print(f"    Book line             : {book_total}")
        print(f"    Edge                  : {edge:+.2f} goals")
        if abs(edge) < 0.25:
            rec = "PASS (too close to call)"
        elif edge > 0:
            rec = f"OVER {book_total} ✓"
        else:
            rec = f"UNDER {book_total} ✓"
        print(f"    Recommendation        : {rec}")

    # ── MONEYLINE ────────────────────────────────────────────────────────────
    home_edge = (
        features.get("home_goal_diff", 0) * 0.15
        + features.get("home_offense_vs_away_defense", 0) * 0.10
        + features.get("home_recent_margin", 0) * 0.10
        + features.get("home_recent_win_pct", 0.5) * 0.20
        - features.get("away_recent_win_pct", 0.5) * 0.20
        + features.get("home_playoff_margin", 0) * 0.04
        - features.get("away_playoff_margin", 0) * 0.04
        + features.get("h2h_home_team_margin", 0) * 0.03
        + (features.get("home_goalie_sv_pct", league_avg_sv) - league_avg_sv) * 5
        - (features.get("away_goalie_sv_pct", league_avg_sv) - league_avg_sv) * 5
        + 0.03  # home ice in playoffs (~3% bump)
    )
    # Convert to rough win probability (sigmoid-ish, bounded 25-75%)
    home_win_prob = min(0.75, max(0.25, 0.50 + home_edge))
    away_win_prob = 1 - home_win_prob

    print(f"\n  MONEYLINE")
    print(f"    Model home win prob    : {home_win_prob:.1%}")
    print(f"    Model away win prob    : {away_win_prob:.1%}")
    if "ml_home" in lines:
        book_home_prob = american_to_prob(lines["ml_home"])
        book_away_prob = american_to_prob(lines["ml_away"])
        home_ml_edge = home_win_prob - book_home_prob
        away_ml_edge = away_win_prob - book_away_prob
        print(f"    Book home implied     : {book_home_prob:.1%}  ({lines['ml_home']:+d})")
        print(f"    Book away implied     : {book_away_prob:.1%}  ({lines['ml_away']:+d})")
        print(f"    Home ML edge          : {home_ml_edge:+.1%}")
        print(f"    Away ML edge          : {away_ml_edge:+.1%}")
        best_edge = max(home_ml_edge, away_ml_edge)
        if best_edge < 0.03:
            ml_rec = "PASS (edge < 3%)"
        elif home_ml_edge >= away_ml_edge:
            ml_rec = f"BET {home_team} ML ({lines['ml_home']:+d}) ✓"
        else:
            ml_rec = f"BET {away_team} ML ({lines['ml_away']:+d}) ✓"
        print(f"    Recommendation        : {ml_rec}")

    # ── PUCK LINE ─────────────────────────────────────────────────────────────
    # Estimate cover probability: strong favorites (>60% win prob) cover ~48% in playoffs
    # Underdogs cover more often than expected due to variance
    print(f"\n  PUCK LINE (-1.5)")
    if home_win_prob >= 0.55:
        fav, fav_cover_prob = home_team, max(0.30, home_win_prob - 0.15)
        dog, dog_cover_prob = away_team, 1 - fav_cover_prob
    elif away_win_prob >= 0.55:
        fav, fav_cover_prob = away_team, max(0.30, away_win_prob - 0.15)
        dog, dog_cover_prob = home_team, 1 - fav_cover_prob
    else:
        fav, fav_cover_prob = home_team, 0.40
        dog, dog_cover_prob = away_team, 0.60

    print(f"    Model favorite        : {fav}")
    print(f"    Fav -1.5 cover prob   : {fav_cover_prob:.1%}")
    print(f"    Dog +1.5 cover prob   : {dog_cover_prob:.1%}")

    if "pl_favorite" in lines:
        pl_fav_team = home_team if lines["pl_favorite"] == "HOME" else away_team
        pl_dog_team = away_team if lines["pl_favorite"] == "HOME" else home_team
        candidates = []
        if "pl_fav_odds" in lines:
            odds = lines["pl_fav_odds"]
            model_prob = fav_cover_prob if pl_fav_team == fav else 1 - dog_cover_prob
            candidates.append((f"{pl_fav_team} -1.5", odds, model_prob))
        if "pl_dog_odds" in lines:
            odds = lines["pl_dog_odds"]
            model_prob = dog_cover_prob if pl_dog_team == dog else 1 - fav_cover_prob
            candidates.append((f"{pl_dog_team} +1.5", odds, model_prob))

        best_side, best_edge = None, None
        for side, odds, model_prob in candidates:
            book_pl_prob = american_to_prob(odds)
            pl_edge = model_prob - book_pl_prob
            print(f"    Book {side:<12}    : {book_pl_prob:.1%}  ({odds:+d})")
            print(f"    {side:<17} edge: {pl_edge:+.1%}")
            if best_edge is None or pl_edge > best_edge:
                best_side, best_edge = side, pl_edge
        pl_rec = f"BET {best_side} ✓" if best_edge is not None and best_edge > 0.03 else "PASS (edge < 3%)"
        print(f"    Recommendation        : {pl_rec}")

    print("\n" + "=" * 60)
    print("  NOTE: Rule-based model only. Train on historical data for")
    print("  real edge. Never bet more than you can afford to lose.")
    print("=" * 60)


# ── MATCHUP PROMPT ────────────────────────────────────────────────────────────

def prompt_matchup(team_stats, goalie_stats, valid_teams):
    print("\n" + "=" * 60)
    print("  MATCHUP SETUP")
    print("=" * 60)
    print(f"\n  Teams: {', '.join(valid_teams)}\n")

    while True:
        home = input("  Home team abbreviation (e.g. FLA): ").strip().upper()
        if home in valid_teams:
            break
        print(f"  ⚠ '{home}' not found. Choose from: {', '.join(valid_teams)}")

    while True:
        away = input("  Away team abbreviation (e.g. TBL): ").strip().upper()
        if away in valid_teams and away != home:
            break
        elif away == home:
            print("  ⚠ Away team can't be same as home.")
        else:
            print(f"  ⚠ '{away}' not found.")

    print(f"\n  --- Goalie Selection ---")
    home_goalie = prompt_goalie("home", home, goalie_stats)
    away_goalie = prompt_goalie("away", away, goalie_stats)

    return home, away, home_goalie, away_goalie


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SEASON = "20252026"

    print("Loading data...")
    print("  Fetching team stats...")
    team_stats = get_team_stats(SEASON)

    print("  Fetching goalie stats (regular season + playoffs)...")
    goalie_stats = get_combined_goalie_stats(SEASON)

    print("  Detecting playoff teams...")
    playoff_teams = get_playoff_teams(SEASON)
    print(f"  ✓ {len(playoff_teams)} teams: {', '.join(playoff_teams)}")

    print("  Fetching regular-season and playoff game logs...")
    game_logs = get_all_teams_game_logs(playoff_teams, SEASON, game_types=(2, 3))
    if game_logs.empty:
        print("  ✓ 0 game records loaded")
    else:
        counts = game_logs["game_type"].value_counts().to_dict()
        regular_records = counts.get(2, 0)
        playoff_records = counts.get(3, 0)
        print(
            f"  ✓ {len(game_logs)} completed game records loaded "
            f"({regular_records} regular season, {playoff_records} playoffs)"
        )

    # Matchup input
    home, away, home_goalie, away_goalie = prompt_matchup(
        team_stats, goalie_stats, playoff_teams
    )

    # Betting lines input
    lines = prompt_lines()

    # Build features
    features = build_matchup_features(
        home, away, team_stats, game_logs,
        home_goalie=home_goalie, away_goalie=away_goalie,
    )

    # Predict
    make_prediction(home, away, features, lines)
