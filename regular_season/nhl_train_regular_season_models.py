"""
NHL Regular Season Model Trainer
==================================
Trains models from nhl_regular_season_history.csv (built with rolling,
no-leakage features) and saves nhl_models_regular_season.pkl.

Usage:
    python nhl_train_regular_season_models.py
    python nhl_train_regular_season_models.py --csv path/to/file.csv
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

CSV_PATH = "nhl_regular_season_history.csv"
OUT_PATH = "nhl_models_regular_season.pkl"

if "--csv" in sys.argv:
    idx = sys.argv.index("--csv")
    CSV_PATH = sys.argv[idx + 1]

# Matches the rolling features produced by nhl_regular_season_scraper.py
FEATURES = [
    "home_gf_pg", "home_ga_pg", "home_goal_diff",
    "away_gf_pg", "away_ga_pg", "away_goal_diff",
    "home_recent_gf", "home_recent_ga", "home_recent_win_pct", "home_recent_margin",
    "away_recent_gf", "away_recent_ga", "away_recent_win_pct", "away_recent_margin",
    "implied_total", "home_off_vs_away_def", "away_off_vs_home_def",
    "h2h_games", "h2h_total", "h2h_home_win_pct",
]


def prepare_data(csv_path):
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"  {len(df)} games, {df['season'].nunique()} seasons")

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        print(f"  ! Missing expected columns: {missing}")
        print("  Filling missing columns with 0 — check your scraper output.")
        for col in missing:
            df[col] = 0

    df = df.dropna(subset=FEATURES + ["total_goals", "home_win", "home_covered_pl"])
    print(f"  {len(df)} clean rows after dropping missing values")
    return df


print("=" * 60)
print("  NHL REGULAR SEASON MODEL TRAINER")
print("=" * 60)

df = prepare_data(CSV_PATH)

X       = df[FEATURES].values
y_total = df["total_goals"].values
y_ml    = df["home_win"].values.astype(int)
y_pl    = df["home_covered_pl"].values.astype(int)

scaler = StandardScaler()
X_sc   = scaler.fit_transform(X)

kf  = KFold(n_splits=5, shuffle=True, random_state=42)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n── CROSS-VALIDATION ─────────────────────────────────────")
baseline_mae = np.mean(np.abs(y_total - y_total.mean()))
print(f"  Baseline MAE (predict mean): {baseline_mae:.3f}")
print(f"  League avg total this dataset: {y_total.mean():.2f}")

# Totals
r_mae = -cross_val_score(Ridge(alpha=1.0), X_sc, y_total, cv=kf, scoring="neg_mean_absolute_error")
x_mae = -cross_val_score(
    XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                 subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0),
    X, y_total, cv=kf, scoring="neg_mean_absolute_error"
)
print(f"  Ridge MAE:    {r_mae.mean():.3f} +/- {r_mae.std():.3f}")
print(f"  XGBoost MAE:  {x_mae.mean():.3f} +/- {x_mae.std():.3f}")

# Moneyline
base_ll = -(y_ml.mean() * np.log(max(y_ml.mean(), 1e-9)) +
            (1 - y_ml.mean()) * np.log(max(1 - y_ml.mean(), 1e-9)))
x_ll = -cross_val_score(
    CalibratedClassifierCV(
        XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0),
        cv=5),
    X, y_ml, cv=skf, scoring="neg_log_loss"
)
print(f"  ML home win rate this dataset: {y_ml.mean():.1%}")
print(f"  ML baseline log-loss: {base_ll:.4f}")
print(f"  ML XGBoost log-loss:  {x_ll.mean():.4f} +/- {x_ll.std():.4f}")

# Puck line
x_pl = -cross_val_score(
    CalibratedClassifierCV(
        XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0),
        cv=5),
    X, y_pl, cv=skf, scoring="neg_log_loss"
)
print(f"  PL home cover rate this dataset: {y_pl.mean():.1%}")
print(f"  PL XGBoost log-loss: {x_pl.mean():.4f} +/- {x_pl.std():.4f}")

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
    print(f"  {f:<25}: {v:.4f}")

model_data = {
    "model_context": "regular_season",   # <-- required so nhl_regular_season.py will load it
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
print("\nIMPORTANT: this file includes model_context='regular_season',")
print("which nhl_regular_season.py checks for before loading it.")
print("This prevents your playoff model from accidentally being used")
print("for regular season games, and vice versa.")
