"""
NHL Model Trainer
==================
Run this once (or whenever you get new data) to train models
from nhl_playoff_history.csv and save nhl_models.pkl.

Usage:
    python nhl_train_models.py
    python nhl_train_models.py --csv path/to/nhl_playoff_history.csv
"""

import sys
import pickle
import pandas as pd
import numpy as np
from xgboost import XGBRegressor, XGBClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
from pathlib import Path

CSV_PATH = "nhl_playoff_history.csv"
OUT_PATH = "nhl_models.pkl"

if "--csv" in sys.argv:
    idx = sys.argv.index("--csv")
    CSV_PATH = sys.argv[idx + 1]

FEATURES = [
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


def add_engineered_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["game_id_str"] = df["game_id"].astype(str)
    df["playoff_round"]  = df["game_id_str"].str[7].astype(int)
    df["game_in_series"] = df["game_id_str"].str[9].astype(int)
    df["series_id"]      = df["season"].astype(str) + "_" + df["game_id_str"].str[7:9]
    df = df.sort_values(["season", "date", "game_id"]).reset_index(drop=True)

    # Days rest (capped at 10, within-playoff only)
    tg = []
    for _, row in df.iterrows():
        for team in [row["home_team"], row["away_team"]]:
            tg.append({"season": row["season"], "date": row["date"],
                       "team": team, "game_id": row["game_id"]})
    tg = pd.DataFrame(tg).sort_values(["team","season","date"]).reset_index(drop=True)
    tg["prev_date"] = tg.groupby(["team","season"])["date"].shift(1)
    tg["days_rest"] = (tg["date"] - tg["prev_date"]).dt.days
    tg.loc[tg["days_rest"] > 10, "days_rest"] = np.nan
    tg.loc[tg["days_rest"] < 1,  "days_rest"] = np.nan
    rest_map = tg.set_index(["game_id","team"])["days_rest"]
    df["home_days_rest"] = df.apply(lambda r: rest_map.get((r["game_id"], r["home_team"]), np.nan), axis=1).fillna(2)
    df["away_days_rest"] = df.apply(lambda r: rest_map.get((r["game_id"], r["away_team"]), np.nan), axis=1).fillna(2)
    df["rest_advantage"] = df["home_days_rest"] - df["away_days_rest"]

    # Series rolling features
    series_rows = []
    for sid, grp in df.groupby("series_id"):
        grp = grp.sort_values("game_in_series").reset_index(drop=True)
        hw = aw = 0
        for _, row in grp.iterrows():
            series_rows.append({
                "game_id":           row["game_id"],
                "series_home_wins":  hw,
                "series_away_wins":  aw,
                "is_elimination":    int(hw == 3 or aw == 3),
                "home_leads_series": int(hw > aw),
                "series_tied":       int(hw == aw),
            })
            hw += row["home_win"]
            aw += (1 - row["home_win"])

    s_df = pd.DataFrame(series_rows)
    df = df.merge(s_df, on="game_id", how="left")
    return df


print(f"Loading {CSV_PATH}...")
raw = pd.read_csv(CSV_PATH)
print(f"  {len(raw)} games, {raw['season'].nunique()} seasons")

df = add_engineered_features(raw)
df = df.dropna(subset=FEATURES)
print(f"  {len(df)} clean rows after feature engineering")

X        = df[FEATURES].values
y_total  = df["total_goals"].values
y_ml     = df["home_win"].values.astype(int)
y_pl     = df["home_covered_pl"].values.astype(int)

scaler   = StandardScaler()
X_sc     = scaler.fit_transform(X)

kf  = KFold(n_splits=5, shuffle=True, random_state=42)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n── CROSS-VALIDATION ─────────────────────────────────────")
baseline_mae = np.mean(np.abs(y_total - y_total.mean()))
print(f"  Baseline MAE (predict mean): {baseline_mae:.3f}")

# Totals
r_mae = -cross_val_score(Ridge(alpha=1.0), X_sc, y_total, cv=kf, scoring="neg_mean_absolute_error")
x_mae = -cross_val_score(
    XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                 subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0),
    X, y_total, cv=kf, scoring="neg_mean_absolute_error"
)
print(f"  Ridge MAE:    {r_mae.mean():.3f} ± {r_mae.std():.3f}")
print(f"  XGBoost MAE:  {x_mae.mean():.3f} ± {x_mae.std():.3f}")

# ML
base_ll = -np.mean(y_ml * np.log(0.5) + (1-y_ml) * np.log(0.5))
x_ll = -cross_val_score(
    CalibratedClassifierCV(
        XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0),
        cv=5),
    X, y_ml, cv=skf, scoring="neg_log_loss"
)
print(f"  ML baseline log-loss: {base_ll:.4f}")
print(f"  ML XGBoost log-loss:  {x_ll.mean():.4f} ± {x_ll.std():.4f}")

# PL
x_pl = -cross_val_score(
    CalibratedClassifierCV(
        XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0),
        cv=5),
    X, y_pl, cv=skf, scoring="neg_log_loss"
)
print(f"  PL XGBoost log-loss:  {x_pl.mean():.4f} ± {x_pl.std():.4f}")

print("\n── TRAINING FINAL MODELS ────────────────────────────────")
use_xgb_totals = x_mae.mean() < r_mae.mean()

if use_xgb_totals:
    totals_model = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                                 subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
    totals_model.fit(X, y_total)
    totals_scaled = False
    print("  Totals: XGBoost")
else:
    totals_model = Ridge(alpha=1.0)
    totals_model.fit(X_sc, y_total)
    totals_scaled = True
    print("  Totals: Ridge")

ml_model = CalibratedClassifierCV(
    XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03,
                  subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0),
    cv=5
)
ml_model.fit(X, y_ml)
print("  Moneyline: XGBoost (calibrated)")

pl_model = CalibratedClassifierCV(
    XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03,
                  subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0),
    cv=5
)
pl_model.fit(X, y_pl)
print("  Puck Line: XGBoost (calibrated)")

# Feature importance
xgb_check = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, verbosity=0)
xgb_check.fit(X, y_total)
imp = pd.Series(xgb_check.feature_importances_, index=FEATURES)
print("\nTop 10 features (totals):")
for f, v in imp.sort_values(ascending=False).head(10).items():
    print(f"  {f:<35}: {v:.4f}")

model_data = {
    "features":      FEATURES,
    "totals_model":  totals_model,
    "totals_scaled": totals_scaled,
    "ml_model":      ml_model,
    "pl_model":      pl_model,
    "scaler":        scaler,
    "totals_mae":    float(min(r_mae.mean(), x_mae.mean())),
    "ml_logloss":    float(x_ll.mean()),
    "baseline_mae":  float(baseline_mae),
    "n_games":       len(df),
    "seasons":       sorted(df["season"].unique().tolist()),
}

out = Path(OUT_PATH)
with open(out, "wb") as f:
    pickle.dump(model_data, f)

print(f"\nSaved to {out.resolve()}")
print(f"  Games: {len(df)}  |  Seasons: {len(model_data['seasons'])}")
print(f"  Totals MAE: {model_data['totals_mae']:.3f}  |  ML log-loss: {model_data['ml_logloss']:.4f}")
