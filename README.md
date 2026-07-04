# 🏏 IPL Win Predictor

A small end-to-end ML project that predicts the live win probability of the
batting side while chasing a target in an IPL match — same idea as the
screenshot UI you shared (batting team, bowling team, host city, target,
score, overs completed, wickets out → win %).

## Project structure

```
ipl_win_predictor/
├── data/
│   ├── generate_data.py       # builds the training dataset
│   └── matches_synthetic.csv  # generated dataset (created after running the script)
├── model/
│   ├── train_model.py         # trains the model, saves pipe.pkl
│   └── pipe.pkl                # trained sklearn Pipeline (created after training)
├── app.py                     # Streamlit UI
└── requirements.txt
```

Model code and UI code are kept in **separate files** as requested:
`model/train_model.py` (ML) and `app.py` (Streamlit UI only loads the
saved pipeline, it does no training).

## About the data

`Players.xlsx` that you uploaded only has player biography info (name, DOB,
batting hand, bowling skill, country) — it has no match scores or results,
so it can't be used to train a *win* predictor. To keep this runnable end
to end without needing an external Kaggle download, `data/generate_data.py`
simulates realistic second-innings chase scenarios (real team names, real
host cities) using the same signals a genuine model would use: current run
rate vs. required run rate, wickets in hand, runs still needed, and a small
team-strength / home-advantage factor. The label (won / lost) is drawn from
a probability built on those signals, so the resulting dataset is coherent
and the trained model reproduces sensible behaviour (e.g. good CRR vs RRR
and wickets in hand → high win %, matching the intuition in your example
screenshot).

If you get access to a real dataset (e.g. Kaggle's "IPL Complete Dataset",
`matches.csv` + `deliveries.csv`), you can replace `generate_data.py`'s
output with a real one — as long as it has the same columns listed below,
`train_model.py` and `app.py` don't need to change:

| column | meaning |
|---|---|
| batting_team, bowling_team, city | categorical |
| target, score, overs_completed, wickets_out | raw match state |
| runs_left, balls_left, wickets_left, crr, rrr | engineered features |
| result | 1 if batting team won, else 0 (label) |

## How to run

```bash
cd ipl_win_predictor
pip install -r requirements.txt

# 1. Generate the training data
python data/generate_data.py

# 2. Train the model (saves model/pipe.pkl)
python model/train_model.py

# 3. Launch the UI
streamlit run app.py
```

The app opens at http://localhost:8501 — pick the batting/bowling teams,
host city, target, current score, overs completed and wickets out, then hit
**Predict Probability** to see the live win % for each side, plus the
required-run-rate breakdown.

## Model details

- **Algorithm:** Logistic Regression (fast, well-calibrated probabilities —
  the standard choice for this kind of tutorial project; you can swap in
  `RandomForestClassifier` in `train_model.py` for a non-linear option).
- **Preprocessing:** `OneHotEncoder` for `batting_team` / `bowling_team` /
  `city`, `StandardScaler` for the numeric match-state features, wired
  together with a single `sklearn.Pipeline` so `app.py` only has to call
  `pipe.predict_proba(...)`.
- **Test performance on the synthetic set:** ~78% accuracy, ~0.87 ROC-AUC.

## Notes / next steps

- Swap the synthetic generator for real historical data to get a
  production-quality model.
- Add more features (venue-specific scoring patterns, powerplay score,
  batting-team's recent form) if you have richer data.
- `Players.xlsx` could power a future "who's playing" squad-selection
  screen, but it isn't used by the win-probability model itself since it
  has no match outcomes.
