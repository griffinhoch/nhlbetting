"""
NHL Playoff Prediction Model
=============================
Data-informed predictions for Over/Under, Moneyline, and Puck Line.

Models trained on 522 playoff games (2018-2025, skipping COVID seasons).
Key findings from data:
  - Elimination games go under 6.5 at 67.7% rate
  - Game 7s average only 5.27 goals
  - Round 3 (Conference Finals) lowest scoring (avg 5.61)
  - Home team facing elimination wins only 32.4% of the time
  - Away rest advantage is surprisingly predictive for ML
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

# ── HISTORICAL INSIGHTS (from 522 playoff games 2018-2025) ───────────────────
# These are used as fallback weights when model features are missing
HISTORICAL = {
    "avg_total":          6.00,
    "under_6_5_rate":     0.586,
    "home_win_rate":      0.525,
    "home_pl_cover_rate": 0.349,
    # Context adjustments
    "elim_game_avg":      5.64,
    "game7_avg":          5.27,
    "round1_avg":         6.12,
    "round2_avg":         5.83,
    "round3_avg":         5.61,
    "round4_avg":         6.47,
    # Series score home win rates
    "series_home_win": {
        (0,0): 0.60, (1,0): 0.54, (0,1): 0.61,
        (2,0): 0.59, (0,2): 0.50, (2,1): 0.50,
        (1,2): 0.62, (3,0): 0.41, (0,3): 0.20,
        (3,1): 0.42, (1,3): 0.20, (3,2): 0.36, (2,3): 0.50,
    },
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
    "playoff_round", "game_in_series",
    "home_days_rest", "away_days_rest", "rest_advantage",
    "is_elimination", "home_leads_series", "series_tied",
    "series_home_wins", "series_away_wins",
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

def get_team_stats(season="20252026"):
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
    year = str(season)[-4:]
    for bid in (year, season):
        try:
            data = get_json(f"{WEB_BASE}/playoff-bracket/{bid}")
            teams = _extract_abbrevs(data)
            if teams:
                return sorted(teams)
        except Exception as e:
            print(f"  ! Bracket/{bid}: {e}")
    try:
        data = get_json(f"{WEB_BASE}/playoff-series/carousel/{season}/")
        teams = _extract_abbrevs(data)
        if teams:
            return sorted(teams)
    except Exception as e:
        print(f"  ! Carousel: {e}")

    print("  Using hardcoded 2026 playoff teams")
    return sorted([
        "CAR", "COL", "MTL", "VGK",
    ])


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
        rows.append({
            "game_id":    game.get("id"),
            "date":       game.get("gameDate"),
            "game_type":  game_type,
            "team":       team,
            "opponent":   game.get(opp_key, {}).get("abbrev"),
            "is_home":    is_home,
            "team_score": ts,
            "opp_score":  os,
            "total_goals":ts + os,
            "win":        int(ts > os),
            "margin":     ts - os,
            "covered_pl": int((ts - os) >= 1.5),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
    return df


def get_all_teams_game_logs(teams, season="20252026"):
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
    return pd.concat(frames, ignore_index=True).sort_values(["team","date"]).reset_index(drop=True)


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
    frames = [
        _fetch_goalie_stats(season, 2, 10),
        _fetch_goalie_stats(season, 3, 1),
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    rows = []
    for _, grp in raw.groupby(["player_id", "name", "team"], dropna=False):
        total_gp = grp["gp"].sum()
        reg = grp[grp["game_type"] == 2]
        po  = grp[grp["game_type"] == 3]
        reg_gp  = reg["gp"].sum() if not reg.empty else 0
        po_gp   = po["gp"].sum()  if not po.empty  else 0
        reg_sv  = float(reg["save_pct"].iloc[0]) if not reg.empty else 0
        reg_gaa = float(reg["gaa"].iloc[0])      if not reg.empty else 0
        po_sv   = float(po["save_pct"].iloc[0])  if not po.empty  else 0
        po_gaa  = float(po["gaa"].iloc[0])        if not po.empty  else 0
        # Playoff games weighted 3x — hot playoff goalie matters more than 82-game RS avg
        if po_gp > 0 and reg_gp > 0:
            w_reg = reg_gp; w_po = po_gp * 3; w_tot = w_reg + w_po
            sv  = (reg_sv * w_reg  + po_sv  * w_po)  / w_tot
            gaa = (reg_gaa * w_reg + po_gaa * w_po) / w_tot
        elif po_gp > 0:
            sv, gaa = po_sv, po_gaa
        else:
            sv, gaa = reg_sv, reg_gaa
        rows.append({
            "player_id":  grp["player_id"].iloc[0],
            "name":       grp["name"].iloc[0],
            "team":       grp["team"].iloc[0],
            "gp":         total_gp,
            "regular_gp": reg_gp,
            "playoff_gp": po_gp,
            "reg_sv_pct": round(reg_sv, 4),
            "po_sv_pct":  round(po_sv, 4),
            "reg_gaa":    round(reg_gaa, 3),
            "po_gaa":     round(po_gaa, 3),
            "wins":       grp["wins"].sum(),
            "save_pct":   round(sv, 4),
            "gaa":        round(gaa, 3),
            "shutouts":   grp["shutouts"].sum(),
        })
    return (pd.DataFrame(rows)
            .sort_values(["team","gp"], ascending=[True,False])
            .reset_index(drop=True))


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
            po_gp  = row.get("playoff_gp", 0)
            reg_sv = row.get("reg_sv_pct", row.get("save_pct", 0))
            po_sv  = row.get("po_sv_pct", 0)
            if po_gp > 0:
                sv_str = f"RS: {reg_sv:.3f} / PO: {po_sv:.3f} (wtd: {row['save_pct']:.3f})"
            else:
                sv_str = f"SV%: {row['save_pct']:.3f}"
            print(f"    [{i+1}] {row['name']:<25} {sv_str}  GAA: {row['gaa']:.2f}  "
                  f"RS: {row.get('regular_gp',0)}gp  PO: {po_gp}gp")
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
    print(f"  ! Not found — skipping goalie for {team}")
    return None


# ── SERIES CONTEXT PROMPT ─────────────────────────────────────────────────────

def prompt_series_context():
    """Ask for playoff round, game number, and series score."""
    print("\n" + "=" * 60)
    print("  SERIES CONTEXT")
    print("=" * 60)
    ctx = {}

    # Round
    while True:
        r = input("\n  Playoff round (1=First, 2=Second, 3=Conf Final, 4=Final): ").strip()
        if r in ("1","2","3","4"):
            ctx["playoff_round"] = int(r)
            break
        print("  ! Enter 1, 2, 3, or 4")

    # Game in series
    while True:
        g = input("  Game number in series (1-7): ").strip()
        if g in ("1","2","3","4","5","6","7"):
            ctx["game_in_series"] = int(g)
            break
        print("  ! Enter 1-7")

    # Series score
    print("  Series score so far (wins before this game):")
    while True:
        hw = input("  Home team wins: ").strip()
        aw = input("  Away team wins: ").strip()
        if hw.isdigit() and aw.isdigit() and int(hw) <= 3 and int(aw) <= 3:
            ctx["series_home_wins"] = int(hw)
            ctx["series_away_wins"] = int(aw)
            break
        print("  ! Enter 0-3 for each")

    # Days rest
    print("\n  Days rest since last game:")
    hr = input("  Home team days rest (2-5, or Enter to skip): ").strip()
    ar = input("  Away team days rest (2-5, or Enter to skip): ").strip()
    ctx["home_days_rest"] = float(hr) if hr.isdigit() else 2.0
    ctx["away_days_rest"] = float(ar) if ar.isdigit() else 2.0
    ctx["rest_advantage"] = ctx["home_days_rest"] - ctx["away_days_rest"]

    hw_i = ctx["series_home_wins"]
    aw_i = ctx["series_away_wins"]
    ctx["is_elimination"]   = int(hw_i == 3 or aw_i == 3)
    ctx["home_leads_series"]= int(hw_i > aw_i)
    ctx["series_tied"]      = int(hw_i == aw_i)

    return ctx


# ── FEATURE BUILDER ───────────────────────────────────────────────────────────

def build_matchup_features(home_team, away_team, team_stats, game_logs,
                            series_ctx, home_goalie=None, away_goalie=None):
    features = {}
    LEAGUE_AVG_SV = 0.905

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

        # Recent form
        team_logs = game_logs[game_logs["team"] == team].sort_values("date")
        recent = team_logs.tail(N_RECENT)
        if not recent.empty:
            features[f"{prefix}_recent_gf"]      = recent["team_score"].mean()
            features[f"{prefix}_recent_ga"]      = recent["opp_score"].mean()
            features[f"{prefix}_recent_total"]   = recent["total_goals"].mean()
            features[f"{prefix}_recent_win_pct"] = recent["win"].mean()
            features[f"{prefix}_recent_margin"]  = recent["margin"].mean()

        po_logs = team_logs[team_logs["game_type"] == 3].tail(N_RECENT)
        if not po_logs.empty:
            features[f"{prefix}_playoff_margin"]  = po_logs["margin"].mean()
            features[f"{prefix}_playoff_win_pct"] = po_logs["win"].mean()
            features[f"{prefix}_playoff_gf"]      = po_logs["team_score"].mean()
            features[f"{prefix}_playoff_ga"]      = po_logs["opp_score"].mean()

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

    features["implied_total"]          = hgf + agf
    features["home_off_vs_away_def"]   = hgf - aga
    features["away_off_vs_home_def"]   = agf - hga
    features["goalie_sv_diff"]         = (features.get("home_goalie_sv", LEAGUE_AVG_SV) -
                                           features.get("away_goalie_sv", LEAGUE_AVG_SV))
    features["pp_matchup"]             = features.get("home_pp_pct", 0) - features.get("away_pk_pct", 0)
    features["pk_matchup"]             = features.get("home_pk_pct", 0) - features.get("away_pp_pct", 0)
    features["home_advantage"]         = hgf - agf

    # Series context
    features.update(series_ctx)

    # H2H this season
    h2h = game_logs[
        (game_logs["team"] == home_team) & (game_logs["opponent"] == away_team)
    ].sort_values("date")
    if not h2h.empty:
        features["h2h_games"]        = len(h2h)
        features["h2h_total"]        = h2h["total_goals"].mean()
        features["h2h_home_win_pct"] = h2h["win"].mean()
        features["h2h_home_margin"]  = h2h["margin"].mean()

    # Series scoring averages (goals per game in THIS series so far)
    series_games = game_logs[
        (game_logs["game_type"] == 3) &
        (
            ((game_logs["team"] == home_team) & (game_logs["opponent"] == away_team)) |
            ((game_logs["team"] == away_team) & (game_logs["opponent"] == home_team))
        )
    ].drop_duplicates(subset="game_id").sort_values("date")

    if not series_games.empty:
        home_rows = series_games[series_games["team"] == home_team]
        away_rows = series_games[series_games["team"] == away_team]
        if not home_rows.empty:
            features["series_home_gf_pg"]   = home_rows["team_score"].mean()
            features["series_home_ga_pg"]   = home_rows["opp_score"].mean()
            features["series_total_pg"]     = home_rows["total_goals"].mean()
            features["series_games_played"] = len(home_rows)
            features["series_home_win_pct"] = home_rows["win"].mean()
        if not away_rows.empty:
            features["series_away_gf_pg"]   = away_rows["team_score"].mean()
            features["series_away_ga_pg"]   = away_rows["opp_score"].mean()
        elif not home_rows.empty:
            # Derive from home rows (flipped)
            features["series_away_gf_pg"]   = home_rows["opp_score"].mean()
            features["series_away_ga_pg"]   = home_rows["team_score"].mean()

        # Series momentum: wins in last 3 games
        if not home_rows.empty and len(home_rows) >= 2:
            last3 = home_rows.tail(3)
            features["series_home_last3_wins"] = int(last3["win"].sum())
            features["series_home_momentum"]   = float(last3["win"].mean() - 0.5)
            features["series_away_last3_wins"] = int((1 - last3["win"]).sum())
            features["series_away_momentum"]   = float((1 - last3["win"]).mean() - 0.5)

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
    raw = input("\n  Over/Under total (e.g. 5.5): ").strip()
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
            if rf: lines["pl_fav_odds"] = int(rf)
            if rd: lines["pl_dog_odds"] = int(rd)
        except ValueError:
            print("  ! Invalid puck line odds")
    return lines


def make_prediction(home_team, away_team, features, lines, models=None):
    LEAGUE_AVG_SV = 0.905

    print("\n" + "=" * 60)
    print(f"  PREDICTION: {home_team} (home) vs {away_team} (away)")
    series_hw = features.get("series_home_wins", 0)
    series_aw = features.get("series_away_wins", 0)
    rnd = features.get("playoff_round", 1)
    gin = features.get("game_in_series", 1)
    is_elim = features.get("is_elimination", 0)
    print(f"  Round {rnd} | Game {gin} | Series: {home_team} leads {series_hw}-{series_aw}" 
          if series_hw >= series_aw else 
          f"  Round {rnd} | Game {gin} | Series: {away_team} leads {series_aw}-{series_hw}")
    print("=" * 60)

    # ── TOTALS ───────────────────────────────────────────────────────────────
    # Try trained model first
    model_total = None
    if models:
        try:
            feat_vec = np.array([[features.get(f, 0) for f in MODEL_FEATURES]])
            if models["totals_scaled"]:
                feat_vec = models["scaler"].transform(feat_vec)
            model_total = float(models["totals_model"].predict(feat_vec)[0])
        except Exception as e:
            print(f"  ! Model prediction failed: {e}")

    # Rule-based total as cross-check
    LEAGUE_AVG_SV = 0.905
    raw_goalie_adj = sum(
        (LEAGUE_AVG_SV - features.get(f"{p}_goalie_sv", LEAGUE_AVG_SV)) * 15
        for p in ("home", "away")
    )
    goalie_adj = max(-0.40, min(0.40, raw_goalie_adj))
    # Round adjustment from historical data
    round_avgs = {1: 6.12, 2: 5.83, 3: 5.61, 4: 6.47}
    round_adj = round_avgs.get(rnd, 6.00) - 6.00
    # Elimination game adjustment
    elim_adj = -0.45 if is_elim else 0.0
    # Game 7 extra adjustment
    g7_adj = -0.35 if gin == 7 else 0.0

    sources = []
    implied_s = features.get("implied_total", 0)
    if implied_s > 0:
        # Blend season stats with historical round avg
        adj_season = implied_s - 0.35 + round_adj + elim_adj + g7_adj + goalie_adj
        sources.append((adj_season, 0.45))

    if features.get("home_recent_total", 0) > 0 and features.get("away_recent_total", 0) > 0:
        recent_implied = (features["home_recent_gf"] + features["away_recent_ga"]) / 2 + \
                         (features["away_recent_gf"] + features["home_recent_ga"]) / 2
        adj_recent = recent_implied + round_adj + elim_adj + g7_adj + goalie_adj
        sources.append((adj_recent, 0.35))

    if features.get("h2h_total", 0) > 0:
        sources.append((features["h2h_total"] + elim_adj + g7_adj, 0.05))

    # Series scoring this series — strong signal if available
    if features.get("series_total_pg", 0) > 0:
        adj_series = features["series_total_pg"] + elim_adj + g7_adj + goalie_adj
        sources.append((adj_series, 0.20))
        if features.get("series_home_gf_pg", 0) > 0 and features.get("series_away_gf_pg", 0) > 0:
            series_implied = (
                (features["series_home_gf_pg"] + features.get("series_away_ga_pg", 0)) / 2 +
                (features["series_away_gf_pg"] + features.get("series_home_ga_pg", 0)) / 2
            )
            sources.append((series_implied + elim_adj + g7_adj + goalie_adj, 0.10))

    if sources:
        w = sum(wt for _, wt in sources)
        rule_total = sum(v * wt for v, wt in sources) / w
    else:
        rule_total = round_avgs.get(rnd, 6.00) + elim_adj + g7_adj + goalie_adj

    # If we have trained model, blend 50/50 with rule-based
    if model_total is not None:
        predicted_total = model_total * 0.5 + rule_total * 0.5
        total_source = f"model ({model_total:.2f}) + rules ({rule_total:.2f})"
    else:
        predicted_total = rule_total
        total_source = "rule-based"

    print(f"\n  TOTALS  [{total_source}]")
    print(f"    Predicted total       : {predicted_total:.2f}")
    print(f"    Context adjustments   : round={round_adj:+.2f}  elim={elim_adj:+.2f}  "
          f"g7={g7_adj:+.2f}  goalie={goalie_adj:+.2f}")
    if features.get("series_total_pg", 0) > 0:
        n = int(features.get("series_games_played", 0))
        print(f"    Series avg total      : {features['series_total_pg']:.2f} goals/game  ({n} games played)")
        print(f"    Series scoring        : {home_team} {features.get('series_home_gf_pg',0):.2f} gf/g  "
              f"{away_team} {features.get('series_away_gf_pg',0):.2f} gf/g")
    print(f"    Historical u6.5 rate  : {HISTORICAL['under_6_5_rate']:.1%}  "
          f"(elim: 67.7%  g7: 57.7%)")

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
    # Try trained model
    model_home_prob = None
    if models:
        try:
            feat_vec = np.array([[features.get(f, 0) for f in MODEL_FEATURES]])
            model_home_prob = float(models["ml_model"].predict_proba(feat_vec)[0][1])
        except Exception:
            pass

    # Rule-based
    home_edge = (
          features.get("home_goal_diff", 0)             * 0.06
        + features.get("home_off_vs_away_def", 0)       * 0.04
        + features.get("home_recent_margin", 0)         * 0.04
        + features.get("home_recent_win_pct", 0.5)      * 0.08
        - features.get("away_recent_win_pct", 0.5)      * 0.08
        + features.get("home_playoff_margin", 0)        * 0.03
        - features.get("away_playoff_margin", 0)        * 0.03
        + features.get("h2h_home_margin", 0)            * 0.02
        + features.get("series_home_momentum", 0)       * 0.06
        - features.get("series_away_momentum", 0)       * 0.06
        + (features.get("home_goalie_sv", LEAGUE_AVG_SV) - LEAGUE_AVG_SV) * 2
        - (features.get("away_goalie_sv", LEAGUE_AVG_SV) - LEAGUE_AVG_SV) * 2
        + 0.025  # home ice
    )
    # Hard cap: rule-based edge capped at ±15% from 50/50
    home_edge = max(-0.15, min(0.15, home_edge))
    # Series context adjustment from historical data
    series_key = (series_hw, series_aw)
    hist_home_win = HISTORICAL["series_home_win"].get(series_key, 0.525)
    # Blend rule edge with historical series win rate
    rule_home_prob = min(0.75, max(0.25, 0.50 + home_edge))
    if is_elim:
        # Elimination: historical data shows big effects, weight it more
        if series_hw < series_aw:  # home team eliminated
            base_prob = 0.324  # home teams facing elimination win 32.4%
        else:
            base_prob = 0.400  # away team facing elimination
        rule_home_prob = rule_home_prob * 0.5 + base_prob * 0.5

    if model_home_prob is not None:
        home_win_prob = model_home_prob * 0.5 + rule_home_prob * 0.5
        ml_source = f"model ({model_home_prob:.1%}) + rules ({rule_home_prob:.1%})"
    else:
        home_win_prob = rule_home_prob * 0.6 + hist_home_win * 0.4
        ml_source = f"rules ({rule_home_prob:.1%}) + hist ({hist_home_win:.1%})"

    home_win_prob = min(0.75, max(0.25, home_win_prob))
    away_win_prob = 1 - home_win_prob

    print(f"\n  MONEYLINE  [{ml_source}]")
    print(f"    Model home win prob   : {home_win_prob:.1%}")
    print(f"    Model away win prob   : {away_win_prob:.1%}")
    print(f"    Historical (series {series_hw}-{series_aw}): {hist_home_win:.1%} home win rate")
    if "series_home_momentum" in features:
        h3 = int(features.get("series_home_last3_wins", 0))
        a3 = int(features.get("series_away_last3_wins", 0))
        print(f"    Series momentum       : {home_team} {h3}/3  {away_team} {a3}/3 (last 3 games)")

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
    # Try trained model
    model_pl_prob = None
    if models:
        try:
            feat_vec = np.array([[features.get(f, 0) for f in MODEL_FEATURES]])
            model_pl_prob = float(models["pl_model"].predict_proba(feat_vec)[0][1])
        except Exception:
            pass

    # Puck line derived directly from win prob — keeps it consistent with ML
    # Cover rate ≈ win_prob - 0.18 (historically in playoffs)
    COVER_DISCOUNT = 0.18
    home_cover_prob = max(0.15, min(0.65, home_win_prob - COVER_DISCOUNT))
    away_cover_prob = max(0.15, min(0.65, away_win_prob - COVER_DISCOUNT))

    if model_pl_prob is not None:
        # Only blend if model agrees on which team is favorite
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
    print(f"    Historical cover rate : {HISTORICAL['home_pl_cover_rate']:.1%} (home -1.5)")
    print(f"    Model {fav} -1.5      : {fav_prob:.1%}")
    print(f"    Model {dog} +1.5      : {dog_prob:.1%}")

    if "pl_side" in lines:
        pl_fav_team = home_team if lines["pl_side"] == "HOME" else away_team
        pl_dog_team = away_team if lines["pl_side"] == "HOME" else home_team
        recs = []

        cover_probs = {
            home_team: home_cover_prob,
            away_team: away_cover_prob,
        }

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

    # ── SUMMARY ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  DATA NOTES:")
    print(f"  - Model trained on 522 playoff games (2018-2025)")
    print(f"  - Totals MAE: ~1.82 goals (baseline: 1.77) — use with caution")
    print(f"  - Under 6.5 hits 58.6% historically in playoffs")
    if is_elim:
        print(f"  - ELIMINATION GAME: under 6.5 hits 67.7% historically")
    if gin == 7:
        print(f"  - GAME 7: avg total only 5.27 goals historically")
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

    # Try to load trained models
    models = None
    model_path = os.path.join(os.path.dirname(__file__), "nhl_models.pkl")
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            models = pickle.load(f)
        print(f"Loaded trained models (MAE: {models['totals_mae']:.3f}, "
              f"ML log-loss: {models['ml_logloss']:.4f})")
    else:
        print("No trained models found — using rule-based predictions")
        print("Run nhl_train_models.py to train models from historical data")

    print("\nLoading live data...")
    print("  [1/4] Team stats...")
    team_stats = get_team_stats(SEASON)
    pp_ok = (team_stats["pp_pct"] > 0).sum()
    print(f"        {len(team_stats)} teams  ({pp_ok} with PP/PK data)")

    print("  [2/4] Goalie stats...")
    goalie_stats = get_combined_goalie_stats(SEASON)
    print(f"        {len(goalie_stats)} goalies loaded")

    print("  [3/4] Playoff teams...")
    playoff_teams = get_playoff_teams(SEASON)
    print(f"        {len(playoff_teams)} teams: {', '.join(playoff_teams)}")

    print("  [4/4] Game logs (regular season + playoffs)...")
    game_logs = get_all_teams_game_logs(playoff_teams, SEASON)
    if not game_logs.empty:
        counts = game_logs["game_type"].value_counts().to_dict()
        print(f"        {len(game_logs)} records  "
              f"({counts.get(2,0)} RS, {counts.get(3,0)} PO)")

    home, away, home_goalie, away_goalie = prompt_matchup(
        team_stats, goalie_stats, playoff_teams
    )
    series_ctx = prompt_series_context()
    lines = prompt_lines()
    features = build_matchup_features(
        home, away, team_stats, game_logs, series_ctx,
        home_goalie=home_goalie, away_goalie=away_goalie,
    )
    make_prediction(home, away, features, lines, models=models)