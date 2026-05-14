"""
NHL Historical Data Scraper
============================
Builds a game-level feature matrix across multiple playoff seasons.
Each row = one playoff game with both teams' season stats as features
plus the actual outcome (total goals, home win, margin).

Skips 2020 and 2021 (COVID bubble — unrepresentative data).

Usage:
    python nhl_historical_scraper.py

Output:
    nhl_playoff_history.csv  — one row per playoff game, ready for model training
"""

import time
import pandas as pd
import requests
from pathlib import Path

WEB_BASE   = "https://api-web.nhle.com/v1"
STATS_BASE = "https://api.nhle.com/stats/rest/en"
TIMEOUT    = 15
OUT_FILE   = "nhl_playoff_history.csv"

# Seasons to scrape (skip 2020=20192020 and 2021=20202021)
SEASONS = [
    "20172018",
    "20182019",
    # skip 20192020 (COVID bubble)
    # skip 20202021 (COVID shortened)
    "20212022",
    "20222023",
    "20232024",
    "20242025",
    # 20252026 is current — add once playoffs finish
]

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


def get_json(url, retries=3):
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(1.5)
            else:
                raise e


def normalize_abbrev(value):
    if isinstance(value, dict):
        return value.get("default", "")
    return str(value or "")


# ── SEASON STATS ──────────────────────────────────────────────────────────────

def get_season_team_stats(season):
    """
    Pull regular season team stats for a given season.
    Returns dict keyed by team abbreviation.
    """
    # Standings for goals per game
    standings_url = f"{WEB_BASE}/standings/{season}-04-18"  # end of regular season
    try:
        data = get_json(standings_url)
    except Exception:
        # Fall back to now for current season
        data = get_json(f"{WEB_BASE}/standings/now")

    team_stats = {}
    for entry in data.get("standings", []):
        abbrev = normalize_abbrev(entry.get("teamAbbrev", ""))
        if not abbrev:
            continue
        gp = entry.get("gamesPlayed", 0) or 0
        team_stats[abbrev] = {
            "gp":               gp,
            "goals_for_pg":     round(entry.get("goalFor", 0) / gp, 4) if gp else 0,
            "goals_against_pg": round(entry.get("goalAgainst", 0) / gp, 4) if gp else 0,
        }

    # REST API for PP%, PK%, shots
    rest_url = (
        f"{STATS_BASE}/team/summary"
        f"?cayenneExp=seasonId={season}%20and%20gameTypeId=2"
        f"&limit=40"
    )
    try:
        for t in get_json(rest_url).get("data", []):
            abbrev = normalize_abbrev(t.get("teamAbbrevs") or t.get("teamAbbrev", ""))
            if not abbrev:
                abbrev = TEAM_NAME_TO_ABBREV.get(t.get("teamFullName", ""), "")
            if abbrev and abbrev in team_stats:
                team_stats[abbrev].update({
                    "pp_pct":           t.get("powerPlayPct", 0),
                    "pk_pct":           t.get("penaltyKillPct", 0),
                    "shots_for_pg":     t.get("shotsForPerGame", 0),
                    "shots_against_pg": t.get("shotsAgainstPerGame", 0),
                })
    except Exception as e:
        print(f"    ! REST API failed for {season}: {e}")

    return team_stats


def get_season_goalie_stats(season):
    """
    Pull regular season goalie stats. Returns dict keyed by team abbreviation
    with the starter's (highest GP) save_pct and gaa.
    """
    url = (
        f"{STATS_BASE}/goalie/summary"
        f"?cayenneExp=seasonId={season}%20and%20gameTypeId=2"
        f"&limit=100&sort=gamesPlayed&dir=desc"
    )
    try:
        data = get_json(url).get("data", [])
    except Exception as e:
        print(f"    ! Goalie stats failed for {season}: {e}")
        return {}

    team_goalies = {}
    for g in data:
        if g.get("gamesPlayed", 0) < 10:
            continue
        abbrev = normalize_abbrev(g.get("teamAbbrevs") or g.get("teamAbbrev", ""))
        if not abbrev:
            abbrev = TEAM_NAME_TO_ABBREV.get(g.get("teamFullName", ""), "")
        if not abbrev:
            continue
        # Keep only the starter (first encountered = most GP since sorted desc)
        if abbrev not in team_goalies:
            team_goalies[abbrev] = {
                "goalie_sv_pct": g.get("savePct", 0),
                "goalie_gaa":    g.get("goalsAgainstAverage", 0),
                "goalie_name":   g.get("goalieFullName", ""),
            }

    return team_goalies


# ── PLAYOFF GAME LOGS ─────────────────────────────────────────────────────────

def get_playoff_games(season):
    """
    Pull all completed playoff games for a season.
    Returns list of dicts with home_team, away_team, scores, date, game_id.
    """
    # Get all playoff teams first
    playoff_teams = get_playoff_teams_for_season(season)
    if not playoff_teams:
        print(f"    ! No playoff teams found for {season}")
        return []

    seen_game_ids = set()
    games = []

    for team in playoff_teams:
        url = f"{WEB_BASE}/club-schedule-season/{team}/{season}"
        try:
            data = get_json(url)
        except Exception as e:
            print(f"    ! {team} schedule failed: {e}")
            continue

        for game in data.get("games", []):
            if game.get("gameType") != 3:
                continue
            gid = game.get("id")
            if gid in seen_game_ids:
                continue
            seen_game_ids.add(gid)

            home = game.get("homeTeam", {})
            away = game.get("awayTeam", {})
            home_score = home.get("score")
            away_score = away.get("score")

            # Skip games without scores (upcoming/in-progress)
            if home_score is None or away_score is None:
                continue

            games.append({
                "game_id":    gid,
                "season":     season,
                "date":       game.get("gameDate"),
                "home_team":  normalize_abbrev(home.get("abbrev", "")),
                "away_team":  normalize_abbrev(away.get("abbrev", "")),
                "home_score": home_score,
                "away_score": away_score,
                "total_goals": home_score + away_score,
                "home_win":   int(home_score > away_score),
                "margin":     home_score - away_score,
                "home_covered_pl": int((home_score - away_score) >= 1.5),
            })

        time.sleep(0.15)

    return games


def get_playoff_teams_for_season(season):
    """Get playoff team list for a historical season."""
    year = str(season)[-4:]

    # Try bracket endpoints
    for bid in (year, season):
        try:
            data = get_json(f"{WEB_BASE}/playoff-bracket/{bid}")
            teams = _extract_abbrevs(data)
            if teams:
                return sorted(teams)
        except Exception:
            pass

    # Fallback: pull from schedule — any team with playoff games
    # Use a known playoff team as seed and walk the bracket
    print(f"    ! Bracket not found for {season}, using schedule fallback")
    return []


def _extract_abbrevs(payload):
    teams = set()
    def walk(v):
        if isinstance(v, dict):
            for key in ("abbrev", "teamAbbrev"):
                a = normalize_abbrev(v.get(key, ""))
                if 2 <= len(a) <= 3 and a not in ("TBD", ""):
                    teams.add(a)
            for child in v.values():
                walk(child)
        elif isinstance(v, list):
            for child in v:
                walk(child)
    walk(payload)
    return teams


# ── FEATURE BUILDER ───────────────────────────────────────────────────────────

def build_game_features(game, team_stats, goalie_stats):
    """
    For a single playoff game, combine both teams' regular season stats
    into a flat feature row. Returns None if stats are missing for either team.
    """
    home = game["home_team"]
    away = game["away_team"]

    home_stats  = team_stats.get(home, {})
    away_stats  = team_stats.get(away, {})
    home_goalie = goalie_stats.get(home, {})
    away_goalie = goalie_stats.get(away, {})

    # Require at least goals per game for both teams
    if not home_stats.get("goals_for_pg") or not away_stats.get("goals_for_pg"):
        return None

    league_avg_sv = 0.905

    row = {
        # Identifiers
        "game_id":   game["game_id"],
        "season":    game["season"],
        "date":      game["date"],
        "home_team": home,
        "away_team": away,

        # Targets
        "total_goals":       game["total_goals"],
        "home_win":          game["home_win"],
        "margin":            game["margin"],
        "home_covered_pl":   game["home_covered_pl"],

        # Home team features
        "home_gf_pg":     home_stats.get("goals_for_pg", 0),
        "home_ga_pg":     home_stats.get("goals_against_pg", 0),
        "home_pp_pct":    home_stats.get("pp_pct", 0),
        "home_pk_pct":    home_stats.get("pk_pct", 0),
        "home_shots_pg":  home_stats.get("shots_for_pg", 0),
        "home_sa_pg":     home_stats.get("shots_against_pg", 0),
        "home_goal_diff": home_stats.get("goals_for_pg", 0) - home_stats.get("goals_against_pg", 0),
        "home_goalie_sv": home_goalie.get("goalie_sv_pct", league_avg_sv),
        "home_goalie_gaa":home_goalie.get("goalie_gaa", 0),
        "home_goalie":    home_goalie.get("goalie_name", ""),

        # Away team features
        "away_gf_pg":     away_stats.get("goals_for_pg", 0),
        "away_ga_pg":     away_stats.get("goals_against_pg", 0),
        "away_pp_pct":    away_stats.get("pp_pct", 0),
        "away_pk_pct":    away_stats.get("pk_pct", 0),
        "away_shots_pg":  away_stats.get("shots_for_pg", 0),
        "away_sa_pg":     away_stats.get("shots_against_pg", 0),
        "away_goal_diff": away_stats.get("goals_for_pg", 0) - away_stats.get("goals_against_pg", 0),
        "away_goalie_sv": away_goalie.get("goalie_sv_pct", league_avg_sv),
        "away_goalie_gaa":away_goalie.get("goalie_gaa", 0),
        "away_goalie":    away_goalie.get("goalie_name", ""),

        # Derived matchup features
        "implied_total":              home_stats.get("goals_for_pg", 0) + away_stats.get("goals_for_pg", 0),
        "home_off_vs_away_def":       home_stats.get("goals_for_pg", 0) - away_stats.get("goals_against_pg", 0),
        "away_off_vs_home_def":       away_stats.get("goals_for_pg", 0) - home_stats.get("goals_against_pg", 0),
        "goalie_sv_diff":             home_goalie.get("goalie_sv_pct", league_avg_sv) - away_goalie.get("goalie_sv_pct", league_avg_sv),
        "pp_matchup":                 home_stats.get("pp_pct", 0) - away_stats.get("pk_pct", 0),
        "pk_matchup":                 home_stats.get("pk_pct", 0) - away_stats.get("pp_pct", 0),
    }

    return row


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    all_rows = []

    for season in SEASONS:
        year_start = season[:4]
        year_end   = season[4:]
        print(f"\n{'='*55}")
        print(f"  Season {year_start}-{year_end[-2:]}")
        print(f"{'='*55}")

        # 1. Pull season stats
        print(f"  Fetching regular season team stats...")
        team_stats = get_season_team_stats(season)
        print(f"    {len(team_stats)} teams loaded")

        print(f"  Fetching goalie stats...")
        goalie_stats = get_season_goalie_stats(season)
        print(f"    {len(goalie_stats)} starters loaded")

        # 2. Pull playoff games
        print(f"  Fetching playoff games...")
        games = get_playoff_games(season)
        print(f"    {len(games)} completed playoff games found")

        if not games:
            print(f"  Skipping {season} — no games found")
            continue

        # 3. Build feature rows
        rows_built = 0
        rows_skipped = 0
        for game in games:
            row = build_game_features(game, team_stats, goalie_stats)
            if row:
                all_rows.append(row)
                rows_built += 1
            else:
                rows_skipped += 1

        print(f"    {rows_built} feature rows built, {rows_skipped} skipped (missing stats)")
        time.sleep(0.5)

    # 4. Save
    if all_rows:
        df = pd.DataFrame(all_rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["season", "date"]).reset_index(drop=True)

        out_path = Path(OUT_FILE)
        df.to_csv(out_path, index=False)

        print(f"\n{'='*55}")
        print(f"  DONE")
        print(f"{'='*55}")
        print(f"  Total games    : {len(df)}")
        print(f"  Seasons        : {df['season'].nunique()}")
        print(f"  Date range     : {df['date'].min().date()} → {df['date'].max().date()}")
        print(f"  Avg total goals: {df['total_goals'].mean():.2f}")
        print(f"  Home win rate  : {df['home_win'].mean():.1%}")
        print(f"  Under rate     : {(df['total_goals'] < 5.5).mean():.1%}  (vs 5.5)")
        print(f"\n  Saved to: {out_path.resolve()}")
        print(f"\n  Columns: {list(df.columns)}")
    else:
        print("\n  No data collected — check API connectivity")
