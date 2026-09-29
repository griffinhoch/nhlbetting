# NHL Betting Prediction Models

A Python-based NHL analytics project that predicts **Over/Under totals, Moneylines, and Puck Lines** for both the **regular season** and **Stanley Cup Playoffs**.

## Models

### Regular Season
Uses rolling pre-game data to avoid data leakage, including:

- Goals for/against
- Recent form
- Head-to-head results
- Goalie performance
- Rest and back-to-backs
- Home-ice advantage
- Sportsbook betting lines

### Playoffs
Uses many of the same team metrics while adding playoff-specific factors such as:

- Playoff round
- Game number
- Series score
- Elimination games
- Game 7 context
- Series momentum
- Rest between games
- Playoff goalie performance

## Machine Learning

The project uses:

- **Ridge Regression**
- **XGBoost Regression**
- **XGBoost Classification**
- **Probability Calibration**
- **5-Fold Cross-Validation**

Separate models are trained for:

- Total goals
- Moneyline win probability
- Puck-line cover probability

## Project Files

```text
Regular Season
├── nhl_regular_season_pipeline.py
├── nhl_regular_season_scraper.py
├── nhl_train_regular_season_models.py
├── nhl_regular_season_history.csv
└── nhl_models_regular_season.pkl

Playoffs
├── nhl_2026playoffs.py
├── nhl_historical_scraper.py
├── nhl_train_models.py
├── nhl_playoff_history.csv
└── nhl_models.pkl
```

## Installation

```bash
pip install pandas numpy requests scikit-learn xgboost
```

## Running the Models

### Regular Season

```bash
python nhl_regular_season_pipeline.py
```

### Playoffs

```bash
python nhl_2026playoffs.py
```

## Data

The project uses NHL API data for team statistics, schedules, game results, goalie statistics, and playoff information.

## Disclaimer

This project is for educational and analytical purposes only. Model predictions are not guarantees of betting outcomes.

## Author

**Griffin Hoch**  
University of Maryland - Information Science
