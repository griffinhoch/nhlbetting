"""
NHL Playoff Prediction Model - Model Training
=============================================
Three separate models:
  1. Totals (Over/Under) — regression on total goals
  2. Moneyline (win probability) — binary classification
  3. Puck Line (cover 1.5) — binary classification

Run AFTER building your dataset with nhl_data_pipeline.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss, mean_absolute_error, brier_score_loss
import warnings
warnings.filterwarnings("ignore")


# ── FEATURE COLUMNS ──────────────────────────────────────────────────────────

FEATURE_COLS = [
    "home_gf_pg", "home_ga_pg", "home_pp_pct", "home_pk_pct", "home_goal_diff",
    "home_recent_gf", "home_recent_ga", "home_recent_total", "home_recent_win_pct",
    "away_gf_pg", "away_ga_pg", "away_pp_pct", "away_pk_pct", "away_goal_diff",
    "away_recent_gf", "away_recent_ga", "away_recent_total", "away_recent_win_pct",
    "implied_total_season", "implied_total_recent", "home_advantage",
]

TARGET_TOTAL = "total_goals"       # regression
TARGET_ML    = "home_win"          # 1 if home wins
TARGET_PL    = "home_covered_pl"   # 1 if home wins by 2+


# ── DATA PREP ────────────────────────────────────────────────────────────────

def prepare_data(df: pd.DataFrame):
    """
    df should have one row per game with FEATURE_COLS + target columns.
    Returns X, y_total, y_ml, y_pl (all aligned, NaNs dropped).
    """
    df = df.dropna(subset=FEATURE_COLS + [TARGET_TOTAL, TARGET_ML, TARGET_PL])
    X = df[FEATURE_COLS].values
    y_total = df[TARGET_TOTAL].values
    y_ml    = df[TARGET_ML].values.astype(int)
    y_pl    = df[TARGET_PL].values.astype(int)
    return X, y_total, y_ml, y_pl, df


# ── MODEL TRAINING ───────────────────────────────────────────────────────────

def train_totals_model(X, y):
    """
    Predict total goals scored. Use Ridge for small samples, GBM for larger.
    Returns fitted scaler + model.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if len(X) < 200:
        # Regularized linear model — better for small playoff samples
        model = Ridge(alpha=1.0)
    else:
        model = GradientBoostingRegressor(
            n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8
        )

    # Time-series CV (don't shuffle playoff game order!)
    tscv = TimeSeriesSplit(n_splits=5)
    maes = cross_val_score(model, X_scaled, y, cv=tscv,
                           scoring="neg_mean_absolute_error")
    print(f"  Totals MAE (CV): {-maes.mean():.3f} ± {maes.std():.3f}")

    model.fit(X_scaled, y)
    return scaler, model


def train_moneyline_model(X, y):
    """
    Predict home win probability. Calibrated for betting (probabilities matter!).
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    base = GradientBoostingClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05
    ) if len(X) >= 200 else LogisticRegression(C=0.5)

    # Calibrate probabilities — critical for converting to implied odds
    model = CalibratedClassifierCV(base, method="isotonic", cv=5)

    tscv = TimeSeriesSplit(n_splits=5)
    log_losses = cross_val_score(model, X_scaled, y, cv=tscv, scoring="neg_log_loss")
    print(f"  ML Log-Loss (CV): {-log_losses.mean():.3f} ± {log_losses.std():.3f}")

    model.fit(X_scaled, y)
    return scaler, model


def train_puckline_model(X, y):
    """
    Predict home team covering -1.5. Same structure as ML model.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    base = GradientBoostingClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05
    ) if len(X) >= 200 else LogisticRegression(C=0.5)

    model = CalibratedClassifierCV(base, method="isotonic", cv=5)

    tscv = TimeSeriesSplit(n_splits=5)
    log_losses = cross_val_score(model, X_scaled, y, cv=tscv, scoring="neg_log_loss")
    print(f"  PL Log-Loss (CV): {-log_losses.mean():.3f} ± {log_losses.std():.3f}")

    model.fit(X_scaled, y)
    return scaler, model


# ── PREDICTION & EDGE CALCULATION ────────────────────────────────────────────

def predict_game(features: dict,
                 totals_scaler, totals_model,
                 ml_scaler, ml_model,
                 pl_scaler, pl_model,
                 book_total: float = None,
                 book_ml_home: int = None,   # American odds e.g. -130
                 book_ml_away: int = None) -> dict:
    """
    Given a feature dict (from build_matchup_features), return predictions
    and edges vs. the book line.
    """
    X = np.array([[features.get(c, 0) for c in FEATURE_COLS]])

    # Total goals prediction
    total_pred = totals_model.predict(totals_scaler.transform(X))[0]

    # Win probabilities
    home_win_prob = ml_model.predict_proba(ml_scaler.transform(X))[0][1]
    home_pl_prob  = pl_model.predict_proba(pl_scaler.transform(X))[0][1]

    result = {
        "predicted_total": round(total_pred, 2),
        "home_win_prob": round(home_win_prob, 3),
        "away_win_prob": round(1 - home_win_prob, 3),
        "home_pl_cover_prob": round(home_pl_prob, 3),
        "away_pl_cover_prob": round(1 - home_pl_prob, 3),
    }

    # Edge vs. book (if lines provided)
    if book_total is not None:
        over_edge = total_pred - book_total
        result["over_edge"] = round(over_edge, 2)
        result["bet_total"] = "OVER" if over_edge > 0.3 else ("UNDER" if over_edge < -0.3 else "PASS")

    if book_ml_home is not None and book_ml_away is not None:
        book_home_prob = american_to_prob(book_ml_home)
        book_away_prob = american_to_prob(book_ml_away)
        result["ml_home_edge"] = round(home_win_prob - book_home_prob, 3)
        result["ml_away_edge"] = round((1 - home_win_prob) - book_away_prob, 3)
        best_ml_edge = max(result["ml_home_edge"], result["ml_away_edge"])
        if best_ml_edge > 0.03:  # 3% edge threshold
            result["bet_ml"] = "HOME" if result["ml_home_edge"] > result["ml_away_edge"] else "AWAY"
        else:
            result["bet_ml"] = "PASS"

    return result


def american_to_prob(odds: int) -> float:
    """Convert American odds to implied probability (with vig)."""
    if odds < 0:
        return (-odds) / (-odds + 100)
    else:
        return 100 / (odds + 100)


def kelly_fraction(prob: float, odds: int, fraction: float = 0.25) -> float:
    """
    Fractional Kelly criterion for bet sizing.
    fraction=0.25 = quarter Kelly (safer, recommended).
    Returns fraction of bankroll to wager.
    """
    if odds < 0:
        b = 100 / (-odds)
    else:
        b = odds / 100
    q = 1 - prob
    k = (b * prob - q) / b
    return max(0, k * fraction)


# ── QUICK DEMO (with synthetic data) ─────────────────────────────────────────

if __name__ == "__main__":
    print("Generating synthetic demo data (replace with real game logs)...")

    np.random.seed(42)
    n = 300  # simulate 300 games

    df = pd.DataFrame({
        "home_gf_pg":         np.random.normal(3.1, 0.4, n),
        "home_ga_pg":         np.random.normal(2.8, 0.4, n),
        "home_pp_pct":        np.random.normal(0.21, 0.04, n),
        "home_pk_pct":        np.random.normal(0.81, 0.03, n),
        "home_goal_diff":     np.random.normal(0.3, 0.6, n),
        "home_recent_gf":     np.random.normal(3.0, 0.7, n),
        "home_recent_ga":     np.random.normal(2.7, 0.7, n),
        "home_recent_total":  np.random.normal(5.7, 1.0, n),
        "home_recent_win_pct":np.random.uniform(0.3, 0.7, n),
        "away_gf_pg":         np.random.normal(2.9, 0.4, n),
        "away_ga_pg":         np.random.normal(3.0, 0.4, n),
        "away_pp_pct":        np.random.normal(0.20, 0.04, n),
        "away_pk_pct":        np.random.normal(0.80, 0.03, n),
        "away_goal_diff":     np.random.normal(-0.1, 0.6, n),
        "away_recent_gf":     np.random.normal(2.8, 0.7, n),
        "away_recent_ga":     np.random.normal(3.0, 0.7, n),
        "away_recent_total":  np.random.normal(5.6, 1.0, n),
        "away_recent_win_pct":np.random.uniform(0.3, 0.7, n),
        "implied_total_season":np.random.normal(5.9, 0.8, n),
        "implied_total_recent":np.random.normal(5.7, 1.0, n),
        "home_advantage":     np.random.normal(0.2, 0.5, n),
    })

    # Synthetic targets (loosely correlated with features)
    df["total_goals"]    = df["implied_total_season"] + np.random.normal(0, 1.2, n)
    df["home_win"]       = (df["home_goal_diff"] + np.random.normal(0, 1, n) > 0).astype(int)
    df["home_covered_pl"]= ((df["home_goal_diff"] + np.random.normal(0, 1, n)) > 1.5).astype(int)

    X, y_total, y_ml, y_pl, df = prepare_data(df)

    print("\nTraining Totals model...")
    totals_scaler, totals_model = train_totals_model(X, y_total)

    print("Training Moneyline model...")
    ml_scaler, ml_model = train_moneyline_model(X, y_ml)

    print("Training Puck Line model...")
    pl_scaler, pl_model = train_puckline_model(X, y_pl)

    # Example prediction
    print("\n── Example Game Prediction ──────────────────────────────")
    example_features = {c: df[c].mean() for c in FEATURE_COLS}
    example_features["home_goal_diff"] = 0.4  # home team slightly better

    pred = predict_game(
        example_features,
        totals_scaler, totals_model,
        ml_scaler, ml_model,
        pl_scaler, pl_model,
        book_total=5.5,
        book_ml_home=-130,
        book_ml_away=110,
    )

    for k, v in pred.items():
        print(f"  {k}: {v}")

    # Kelly sizing example
    kelly = kelly_fraction(pred["home_win_prob"], -130)
    print(f"\n  Kelly fraction on home ML: {kelly:.1%} of bankroll")
