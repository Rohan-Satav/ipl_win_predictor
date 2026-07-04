"""
generate_data.py
-----------------
Builds a synthetic (but statistically realistic) dataset of "second innings
match situations" for an IPL Win Predictor project.

Why synthetic?
No ball-by-ball / match-result IPL dataset was supplied (Players.xlsx only
contains player biography data - name, DOB, batting hand, bowling skill,
country - it has no match scores, so it cannot be used to train a win
predictor). To keep the project fully runnable end-to-end, this script
generates match-chase scenarios using real IPL team names & venues and a
probability model driven by the same signals a real predictor relies on:

    - current run rate (CRR) vs required run rate (RRR)
    - wickets in hand
    - runs still needed
    - relative team strength
    - a small home-city advantage

If you later get access to the real Kaggle "IPL Complete Dataset"
(matches.csv + deliveries.csv), you can swap this script out and feed the
same column schema into train_model.py without changing anything else.

Output: data/matches_synthetic.csv
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

TEAMS = [
    'Chennai Super Kings',
    'Mumbai Indians',
    'Royal Challengers Bangalore',
    'Kolkata Knight Riders',
    'Punjab Kings',
    'Rajasthan Royals',
    'Delhi Capitals',
    'Sunrisers Hyderabad',
    'Gujarat Titans',
    'Lucknow Super Giants',
]

CITIES = [
    'Mumbai', 'Chennai', 'Bangalore', 'Kolkata', 'Delhi', 'Hyderabad',
    'Jaipur', 'Mohali', 'Ahmedabad', 'Lucknow', 'Pune', 'Dharamsala',
    'Visakhapatnam', 'Indore', 'Cuttack', 'Raipur', 'Ranchi', 'Nagpur',
]

# Rough home city for each team (used for a small "home advantage" bump)
HOME_CITY = {
    'Chennai Super Kings': 'Chennai',
    'Mumbai Indians': 'Mumbai',
    'Royal Challengers Bangalore': 'Bangalore',
    'Kolkata Knight Riders': 'Kolkata',
    'Punjab Kings': 'Mohali',
    'Rajasthan Royals': 'Jaipur',
    'Delhi Capitals': 'Delhi',
    'Sunrisers Hyderabad': 'Hyderabad',
    'Gujarat Titans': 'Ahmedabad',
    'Lucknow Super Giants': 'Lucknow',
}

# Subjective relative franchise strength multiplier (purely for generating
# a believable synthetic label - not a real rating).
TEAM_STRENGTH = {
    'Chennai Super Kings': 1.12,
    'Mumbai Indians': 1.15,
    'Royal Challengers Bangalore': 1.02,
    'Kolkata Knight Riders': 1.05,
    'Punjab Kings': 0.92,
    'Rajasthan Royals': 1.00,
    'Delhi Capitals': 0.96,
    'Sunrisers Hyderabad': 0.95,
    'Gujarat Titans': 1.08,
    'Lucknow Super Giants': 1.02,
}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def simulate_one():
    batting_team, bowling_team = RNG.choice(TEAMS, size=2, replace=False)
    city = RNG.choice(CITIES)

    target = int(RNG.integers(120, 226))          # first innings score + 1
    overs_completed = round(float(RNG.uniform(5, 19.5)), 1)
    balls_bowled = min(119, int(round(overs_completed * 6)))
    balls_left = max(1, 120 - balls_bowled)

    # plausible current run rate for a chase around this stage
    crr_base = RNG.normal(loc=target / 20, scale=1.5)
    crr_base = max(3.0, crr_base)
    score = int(min(target - 1, round(crr_base * overs_completed)))
    score = max(0, score)

    runs_left = max(1, target - score)
    rrr = runs_left * 6 / balls_left

    # wickets: more likely low when scoring fast, high when struggling
    pressure = max(0.0, (rrr - crr_base)) / 3
    wicket_lambda = 3 + pressure * 3
    wickets_out = int(min(9, RNG.poisson(wicket_lambda)))
    wickets_left = 10 - wickets_out

    crr = score / overs_completed if overs_completed > 0 else 0

    strength_diff = TEAM_STRENGTH[batting_team] - TEAM_STRENGTH[bowling_team]
    home_bonus = 0.15 if HOME_CITY.get(batting_team) == city else 0.0

    # Core signal: batting side is favoured when CRR > RRR and wickets in hand
    run_rate_edge = (crr - rrr) / 3.0
    wicket_edge = (wickets_left - 5) / 5.0
    chase_pressure = -runs_left / (balls_left + 1) * 0.5

    logit = (
        1.1 * run_rate_edge
        + 0.9 * wicket_edge
        + 0.6 * chase_pressure
        + 1.5 * strength_diff
        + home_bonus
        + RNG.normal(0, 0.35)          # noise
    )
    win_prob = sigmoid(logit)
    batting_team_won = int(RNG.random() < win_prob)

    return {
        'batting_team': batting_team,
        'bowling_team': bowling_team,
        'city': city,
        'target': target,
        'score': score,
        'overs_completed': overs_completed,
        'wickets_out': wickets_out,
        'runs_left': runs_left,
        'balls_left': balls_left,
        'wickets_left': wickets_left,
        'crr': round(crr, 2),
        'rrr': round(rrr, 2),
        'result': batting_team_won,   # 1 = batting team won, 0 = bowling team won
    }


def main(n_rows: int = 20000, out_path: str = None):
    rows = [simulate_one() for _ in range(n_rows)]
    df = pd.DataFrame(rows)
    if out_path is None:
        out_path = __file__.replace('generate_data.py', 'matches_synthetic.csv')
    df.to_csv(out_path, index=False)
    print(f'Wrote {len(df)} rows to {out_path}')
    print(df['result'].value_counts(normalize=True))


if __name__ == '__main__':
    main()
