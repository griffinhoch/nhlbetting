"""
NHL Regular Season Historical Data Scraper - Robust 2026-27 Version
===================================================================
Builds a game-level feature matrix across multiple NHL regular seasons.

What this version fixes:
  - Uses regular-season games only (gameTypeId=2)
  - Includes the 2026-2027 season ID: 20262027
  - Uses rolling stats only, so the model does not leak future data
  - Adds retry/backoff handling for 429 Too Many Requests errors
  - Caches schedule responses so the same team-season is not fetched twice
  - Slows down requests so the NHL API is less likely to rate-limit you

Usage:
    python nhl_regular_season_scraper_robust_2026_2027.py

Output:
    nhl_regular_season_history.csv
"""

import time
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests

WEB_BASE = "https://api-web.nhle.com/v1"
TIMEOUT = 20
OUT_FILE = "nhl_regular_season_history.csv"

# Skip games before both teams have at least this many previous games.
# Early in a season, 2026-27 may build 0 rows until enough regular-season games are completed.
MIN_GAMES_BEFORE = 10

# Slower = fewer 429 errors. If you still get rate limited, increase this to 1.0 or 1.25.
REQUEST_DELAY_SECONDS = 0.75

SEASONS = [
    "20172018",
    "20182019",
    # skip 20192020 (COVID-shortened/bubble season)
    # skip 20202021 (COVID-shortened season)
    "20212022",
    "20222023",
    "20232024",
    "20242025",
    "20252026",
    "20262027",
]

ALL_KNOWN_ABBREVS = [
    "ANA", "ARI", "BOS", "BUF", "CGY", "CAR", "CHI", "COL", "CBJ", "DAL", "DET",
    "EDM", "FLA", "LAK", "MIN", "MTL", "NSH", "NJD", "NYI", "NYR", "OTT", "PHI",
    "PIT", "SJS", "SEA", "STL", "TBL", "TOR", "UTA", "VAN", "VGK", "WSH", "WPG",
]

# Reuse one requests session and cache schedule calls.
SESSION = requests.Session()
SCHEDULE_CACHE: Dict[Tuple[str, str], dict] = {}


def normalize_abbrev(value):
    if isinstance(value, dict):
        return value.get("default", "")
    return str(value or "")


def get_json(url: str, retries: int = 6) -> dict:
    """Fetch JSON with friendly retry logic for NHL API rate limits."""
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, timeout=TIMEOUT)

            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait = int(retry_after)
                else:
                    wait = 8 + attempt * 7
                print(f"    Rate limited by NHL API. Waiting {wait} seconds, then retrying...")
                time.sleep(wait)
                continue

            resp.raise_for_status()
            return resp.json()

        except requests.exceptions.HTTPError as e:
            # 404 usually means the team did not exist in that season or the endpoint has no data.
            if resp.status_code == 404:
                raise e
            if attempt < retries - 1:
                wait = 3 + attempt * 3
                print(f"    HTTP error: {e}. Retrying in {wait} seconds...")
                time.sleep(wait)
            else:
                raise e

        except requests.exceptions.RequestException as e:
            if attempt < retries - 1:
                wait = 3 + attempt * 3
                print(f"    Request error: {e}. Retrying in {wait} seconds...")
                time.sleep(wait)
            else:
                raise e

    raise RuntimeError(f"Failed after {retries} retries: {url}")


def fetch_schedule(team: str, season: str) -> dict:
    """Fetch and cache one team-season schedule."""
    key = (team, season)
    if key in SCHEDULE_CACHE:
        return SCHEDULE_CACHE[key]

    url = f"{WEB_BASE}/club-schedule-season/{team}/{season}"
    data = get_json(url)
    SCHEDULE_CACHE[key] = data

    # Small pause after successful uncached request.
    time.sleep(REQUEST_DELAY_SECONDS)
    return data


# ── GAME LOGS ────────────────────────────────────────────────────────────────

def get_team_game_log(team: str, season: str) -> pd.DataFrame:
    """Pull a team's completed regular-season schedule with results."""
    rows = []
    try:
        data = fetch_schedule(team, season)
    except Exception as e:
        print(f"    ! {team} schedule failed: {e}")
        return pd.DataFrame()

    for game in data.get("games", []):
        if game.get("gameType") != 2:
            continue

        home = game.get("homeTeam", {})
        away = game.get("awayTeam", {})
        home_score = home.get("score")
        away_score = away.get("score")

        # Skip future games that have no final score yet.
        if home_score is None or away_score is None:
            continue

        home_abbrev = normalize_abbrev(home.get("abbrev", ""))
        away_abbrev = normalize_abbrev(away.get("abbrev", ""))
        is_home = home_abbrev == team

        team_score = home_score if is_home else away_score
        opp_score = away_score if is_home else home_score
        opponent = away_abbrev if is_home else home_abbrev

        rows.append({
            "game_id": game.get("id"),
            "date": game.get("gameDate"),
            "team": team,
            "opponent": opponent,
            "is_home": is_home,
            "team_score": team_score,
            "opp_score": opp_score,
            "total_goals": team_score + opp_score,
            "win": int(team_score > opp_score),
            "margin": team_score - opp_score,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    return df


def get_season_active_teams(season: str) -> List[str]:
    """
    Find teams that have a regular-season schedule for this season.
    Uses cached schedule data so we do not request the same team twice later.
    """
    active = []
    for team in ALL_KNOWN_ABBREVS:
        try:
            data = fetch_schedule(team, season)
            games = [g for g in data.get("games", []) if g.get("gameType") == 2]
            if games:
                active.append(team)
        except Exception:
            # Usually means team did not exist that season or endpoint has no schedule.
            continue
    return active


# ── ROLLING FEATURE BUILDER ─────────────────────────────────────────────────

def compute_rolling_features_for_season(season: str, all_logs: Dict[str, pd.DataFrame]) -> List[dict]:
    """
    Build one feature row per game using only data available BEFORE that game.
    This avoids data leakage from future games.
    """
    if not all_logs:
        return []

    combined = pd.concat(all_logs.values(), ignore_index=True)
    combined = combined.drop_duplicates(subset=["game_id", "team"])

    # Home rows define one unique game.
    home_games = combined[combined["is_home"]].copy()
    home_games = home_games.sort_values("date").reset_index(drop=True)

    rows = []
    for _, game in home_games.iterrows():
        home_team = game["team"]
        away_team = game["opponent"]
        game_date = game["date"]
        game_id = game["game_id"]

        home_hist = all_logs.get(home_team, pd.DataFrame())
        away_hist = all_logs.get(away_team, pd.DataFrame())
        if home_hist.empty or away_hist.empty:
            continue

        # Strictly before this game date.
        home_before = home_hist[home_hist["date"] < game_date]
        away_before = away_hist[away_hist["date"] < game_date]

        if len(home_before) < MIN_GAMES_BEFORE or len(away_before) < MIN_GAMES_BEFORE:
            continue

        home_gf_pg = home_before["team_score"].mean()
        home_ga_pg = home_before["opp_score"].mean()
        away_gf_pg = away_before["team_score"].mean()
        away_ga_pg = away_before["opp_score"].mean()

        home_recent = home_before.tail(10)
        away_recent = away_before.tail(10)
        h2h = home_before[home_before["opponent"] == away_team]

        rows.append({
            "game_id": game_id,
            "season": season,
            "date": game_date,
            "home_team": home_team,
            "away_team": away_team,

            # Targets: actual outcome of this game.
            "total_goals": game["total_goals"],
            "home_win": game["win"],
            "margin": game["margin"],
            "home_covered_pl": int(game["margin"] >= 1.5),

            # Rolling season-to-date features.
            "home_gf_pg": round(home_gf_pg, 4),
            "home_ga_pg": round(home_ga_pg, 4),
            "home_goal_diff": round(home_gf_pg - home_ga_pg, 4),
            "home_games_so_far": len(home_before),

            "away_gf_pg": round(away_gf_pg, 4),
            "away_ga_pg": round(away_ga_pg, 4),
            "away_goal_diff": round(away_gf_pg - away_ga_pg, 4),
            "away_games_so_far": len(away_before),

            "home_recent_gf": round(home_recent["team_score"].mean(), 4),
            "home_recent_ga": round(home_recent["opp_score"].mean(), 4),
            "home_recent_win_pct": round(home_recent["win"].mean(), 4),
            "home_recent_margin": round(home_recent["margin"].mean(), 4),

            "away_recent_gf": round(away_recent["team_score"].mean(), 4),
            "away_recent_ga": round(away_recent["opp_score"].mean(), 4),
            "away_recent_win_pct": round(away_recent["win"].mean(), 4),
            "away_recent_margin": round(away_recent["margin"].mean(), 4),

            "implied_total": round(((home_gf_pg + away_ga_pg) / 2) + ((away_gf_pg + home_ga_pg) / 2), 4),
            "home_off_vs_away_def": round(home_gf_pg - away_ga_pg, 4),
            "away_off_vs_home_def": round(away_gf_pg - home_ga_pg, 4),

            "h2h_games": len(h2h),
            "h2h_total": round(h2h["total_goals"].mean(), 4) if not h2h.empty else 0,
            "h2h_home_win_pct": round(h2h["win"].mean(), 4) if not h2h.empty else 0.5,
        })

    return rows


# ── MAIN ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    all_rows = []

    for season in SEASONS:
        year_start = season[:4]
        year_end = season[4:]
        print(f"\n{'=' * 55}")
        print(f"  Season {year_start}-{year_end[-2:]}")
        print(f"{'=' * 55}")

        print("  Checking active teams...")
        active_teams = get_season_active_teams(season)
        print(f"    {len(active_teams)} active teams: {', '.join(active_teams)}")

        if not active_teams:
            print(f"  Skipping {season} — no active teams found")
            continue

        print("  Fetching game logs for all teams...")
        all_logs = {}
        failed_teams = []

        for team in active_teams:
            log = get_team_game_log(team, season)
            if not log.empty:
                all_logs[team] = log
            else:
                failed_teams.append(team)

        print(f"    {len(all_logs)} team logs loaded")
        if failed_teams:
            print(f"    Teams with no completed logs or failed fetches: {', '.join(failed_teams)}")

        # If a full historical season has too many missing teams, pause and retry missing teams once.
        if len(all_logs) < max(1, len(active_teams) - 2) and season != "20262027":
            print("    Missing several team logs. Waiting 30 seconds, then retrying missing teams once...")
            time.sleep(30)
            for team in failed_teams:
                log = get_team_game_log(team, season)
                if not log.empty:
                    all_logs[team] = log
            print(f"    After retry: {len(all_logs)} team logs loaded")

        print("  Building rolling features (no data leakage)...")
        rows = compute_rolling_features_for_season(season, all_logs)
        print(f"    {len(rows)} feature rows built")

        if season == "20262027" and len(rows) == 0:
            print("    Note: 2026-27 may show 0 rows until teams have enough completed regular-season games.")
            print(f"    Current MIN_GAMES_BEFORE = {MIN_GAMES_BEFORE}")

        all_rows.extend(rows)
        time.sleep(2)

    if all_rows:
        df = pd.DataFrame(all_rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["season", "date"]).reset_index(drop=True)

        out_path = Path(OUT_FILE)
        df.to_csv(out_path, index=False)

        print(f"\n{'=' * 55}")
        print("  DONE")
        print(f"{'=' * 55}")
        print(f"  Total games    : {len(df)}")
        print(f"  Seasons        : {df['season'].nunique()}")
        print(f"  Date range     : {df['date'].min().date()} -> {df['date'].max().date()}")
        print(f"  Avg total goals: {df['total_goals'].mean():.2f}")
        print(f"  Home win rate  : {df['home_win'].mean():.1%}")
        print(f"  Under rate     : {(df['total_goals'] < 6.5).mean():.1%}  (vs 6.5)")
        print(f"\n  Saved to: {out_path.resolve()}")
        print(f"\n  Columns: {list(df.columns)}")
    else:
        print("\n  No data collected — check API connectivity or season availability.")
