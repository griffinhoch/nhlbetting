"""
NHL Regular Season Historical Data Scraper
============================================
Builds a game-level feature matrix across multiple regular seasons.

IMPORTANT DIFFERENCE FROM THE PLAYOFF SCRAPER:
Playoff games happen AFTER the regular season ends, so using final-season
stats as features is fine — that info existed before the playoff game.

Regular season games happen DURING the season. Using a team's FINAL
season stats to predict a November game is data leakage — you're using
information from games that haven't happened yet. This scraper instead
computes ROLLING stats (everything up to but not including the game
being predicted), which is what your model would actually have access
to in real time.

Skips 2020 and 2021 (COVID-shortened/bubble seasons).

Usage:
    python nhl_regular_season_scraper.py

Output:
    nhl_regular_season_history.csv
"""

import time
import pandas as pd
import numpy as np
import requests
from pathlib import Path

WEB_BASE   = "https://api-web.nhle.com/v1"
TIMEOUT    = 15
OUT_FILE   = "nhl_regular_season_history.csv"
MIN_GAMES_BEFORE = 10  # skip games before a team has at least 10 games of history this season

SEASONS = [
    "20172018",
    "20182019",
    # skip 20192020 (COVID bubble)
    # skip 20202021 (COVID shortened)
    "20212022",
    "20222023",
    "20232024",
    "20242025",
    "20252026",
]

# Full 32/31/30-team rosters change year to year (Seattle joined 2021-22,
# Utah replaced Arizona 2024-25) — pull the active team list per season
# from the schedule rather than hardcoding, to avoid missing/dead teams.
ALL_KNOWN_ABBREVS = [
    "ANA","ARI","BOS","BUF","CGY","CAR","CHI","COL","CBJ","DAL","DET",
    "EDM","FLA","LAK","MIN","MTL","NSH","NJD","NYI","NYR","OTT","PHI",
    "PIT","SJS","SEA","STL","TBL","TOR","UTA","VAN","VGK","WSH","WPG",
]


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


# ── GAME LOGS (regular season, all teams) ────────────────────────────────────

def get_team_game_log(team, season):
    """Pull a team's full regular season schedule with results."""
    rows = []
    try:
        data = get_json(f"{WEB_BASE}/club-schedule-season/{team}/{season}")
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
        if home_score is None or away_score is None:
            continue  # not played yet

        is_home = normalize_abbrev(home.get("abbrev", "")) == team
        team_score = home_score if is_home else away_score
        opp_score  = away_score if is_home else home_score
        opponent   = normalize_abbrev(away.get("abbrev", "")) if is_home else normalize_abbrev(home.get("abbrev", ""))

        rows.append({
            "game_id":     game.get("id"),
            "date":        game.get("gameDate"),
            "team":        team,
            "opponent":    opponent,
            "is_home":     is_home,
            "team_score":  team_score,
            "opp_score":   opp_score,
            "total_goals": team_score + opp_score,
            "win":         int(team_score > opp_score),
            "margin":      team_score - opp_score,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    return df


def get_season_active_teams(season):
    """
    Confirm which teams actually played in this season by checking
    if their schedule returns any games. Cheap sanity check to skip
    teams that didn't exist yet (e.g. UTA before 2024-25, SEA before 2021-22)
    or no longer exist (ARI after 2023-24).
    """
    active = []
    for team in ALL_KNOWN_ABBREVS:
        try:
            data = get_json(f"{WEB_BASE}/club-schedule-season/{team}/{season}")
            games = [g for g in data.get("games", []) if g.get("gameType") == 2]
            if games:
                active.append(team)
        except Exception:
            continue
        time.sleep(0.05)
    return active


# ── ROLLING FEATURE BUILDER ───────────────────────────────────────────────────

def compute_rolling_features_for_season(season, all_logs):
    """
    Build one feature row per game using only data available BEFORE that
    game (rolling season-to-date stats, not final-season stats).

    all_logs: dict of {team: game_log_df} for every team in this season.
    Returns a list of feature row dicts.
    """
    # Build a single combined frame of every game (deduplicated by game_id)
    combined = pd.concat(all_logs.values(), ignore_index=True)
    combined = combined.drop_duplicates(subset=["game_id", "team"])

    # Only keep rows where this team is HOME — that defines one unique game
    home_games = combined[combined["is_home"]].copy()
    home_games = home_games.sort_values("date").reset_index(drop=True)

    rows = []
    for _, g in home_games.iterrows():
        home_team = g["team"]
        away_team = g["opponent"]
        game_date = g["date"]
        game_id   = g["game_id"]

        home_hist = all_logs.get(home_team, pd.DataFrame())
        away_hist = all_logs.get(away_team, pd.DataFrame())
        if home_hist.empty or away_hist.empty:
            continue

        # Games strictly BEFORE this date (rolling, no leakage)
        home_before = home_hist[home_hist["date"] < game_date]
        away_before = away_hist[away_hist["date"] < game_date]

        if len(home_before) < MIN_GAMES_BEFORE or len(away_before) < MIN_GAMES_BEFORE:
            continue  # not enough history yet this season

        home_gf_pg = home_before["team_score"].mean()
        home_ga_pg = home_before["opp_score"].mean()
        away_gf_pg = away_before["team_score"].mean()
        away_ga_pg = away_before["opp_score"].mean()

        # Recent form: last 10 games before this one
        home_recent = home_before.tail(10)
        away_recent = away_before.tail(10)

        # Head-to-head this season, before this game
        h2h = home_before[home_before["opponent"] == away_team]

        row = {
            "game_id":   game_id,
            "season":    season,
            "date":      game_date,
            "home_team": home_team,
            "away_team": away_team,

            # Targets (actual outcome of this game)
            "total_goals":     g["total_goals"],
            "home_win":        g["win"],
            "margin":          g["margin"],
            "home_covered_pl": int(g["margin"] >= 1.5),

            # Rolling season-to-date features (no leakage)
            "home_gf_pg":      round(home_gf_pg, 4),
            "home_ga_pg":      round(home_ga_pg, 4),
            "home_goal_diff":  round(home_gf_pg - home_ga_pg, 4),
            "home_games_so_far": len(home_before),

            "away_gf_pg":      round(away_gf_pg, 4),
            "away_ga_pg":      round(away_ga_pg, 4),
            "away_goal_diff":  round(away_gf_pg - away_ga_pg, 4),
            "away_games_so_far": len(away_before),

            "home_recent_gf":      round(home_recent["team_score"].mean(), 4),
            "home_recent_ga":      round(home_recent["opp_score"].mean(), 4),
            "home_recent_win_pct": round(home_recent["win"].mean(), 4),
            "home_recent_margin":  round(home_recent["margin"].mean(), 4),

            "away_recent_gf":      round(away_recent["team_score"].mean(), 4),
            "away_recent_ga":      round(away_recent["opp_score"].mean(), 4),
            "away_recent_win_pct": round(away_recent["win"].mean(), 4),
            "away_recent_margin":  round(away_recent["margin"].mean(), 4),

            "implied_total":            round(((home_gf_pg + away_ga_pg) / 2) + ((away_gf_pg + home_ga_pg) / 2), 4),
            "home_off_vs_away_def":     round(home_gf_pg - away_ga_pg, 4),
            "away_off_vs_home_def":     round(away_gf_pg - home_ga_pg, 4),

            "h2h_games":      len(h2h),
            "h2h_total":      round(h2h["total_goals"].mean(), 4) if not h2h.empty else 0,
            "h2h_home_win_pct": round(h2h["win"].mean(), 4) if not h2h.empty else 0.5,
        }
        rows.append(row)

    return rows


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    all_rows = []

    for season in SEASONS:
        year_start = season[:4]
        year_end   = season[4:]
        print(f"\n{'='*55}")
        print(f"  Season {year_start}-{year_end[-2:]}")
        print(f"{'='*55}")

        print("  Checking active teams...")
        active_teams = get_season_active_teams(season)
        print(f"    {len(active_teams)} active teams: {', '.join(active_teams)}")

        if not active_teams:
            print(f"  Skipping {season} — no active teams found")
            continue

        print("  Fetching game logs for all teams...")
        all_logs = {}
        for team in active_teams:
            log = get_team_game_log(team, season)
            if not log.empty:
                all_logs[team] = log
            time.sleep(0.12)
        print(f"    {len(all_logs)} team logs loaded")

        print("  Building rolling features (no data leakage)...")
        rows = compute_rolling_features_for_season(season, all_logs)
        print(f"    {len(rows)} feature rows built")

        all_rows.extend(rows)
        time.sleep(0.5)

    if all_rows:
        df = pd.DataFrame(all_rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["season", "date"]).reset_index(drop=True)

        out_path = Path(OUT_FILE)
        df.to_csv(out_path, index=False)

        print(f"\n{'='*55}")
        print("  DONE")
        print(f"{'='*55}")
        print(f"  Total games    : {len(df)}")
        print(f"  Seasons        : {df['season'].nunique()}")
        print(f"  Date range     : {df['date'].min().date()} -> {df['date'].max().date()}")
        print(f"  Avg total goals: {df['total_goals'].mean():.2f}")
        print(f"  Home win rate  : {df['home_win'].mean():.1%}")
        print(f"  Under rate     : {(df['total_goals'] < 6.5).mean():.1%}  (vs 6.5)")
        print(f"\n  Saved to: {out_path.resolve()}")
        print(f"\n  Columns: {list(df.columns)}")
    else:
        print("\n  No data collected — check API connectivity")