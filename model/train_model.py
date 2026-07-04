"""
train_model.py
----------------
Trains a Win Probability classifier for the IPL Win Predictor project and
saves a single scikit-learn Pipeline (preprocessing + model) to
model/pipe.pkl, which app.py loads directly.

Usage:
    python model/train_model.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, '..', 'data', 'matches_synthetic.csv')
MODEL_OUT = os.path.join(HERE, 'pipe.pkl')

CAT_FEATURES = ['batting_team', 'bowling_team', 'city']
NUM_FEATURES = [
    'target', 'score', 'overs_completed', 'wickets_out',
    'runs_left', 'balls_left', 'wickets_left', 'crr', 'rrr',
]


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), CAT_FEATURES),
            ('num', StandardScaler(), NUM_FEATURES),
        ]
    )
    model = LogisticRegression(max_iter=1000, C=1.0)
    pipe = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('model', model),
    ])
    return pipe


def main():
    if not os.path.exists(DATA_PATH):
        print(f'Dataset not found at {DATA_PATH}.')
        print('Run: python data/generate_data.py first.')
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)

    X = df[CAT_FEATURES + NUM_FEATURES]
    y = df['result']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    print(f'Test accuracy : {acc:.4f}')
    print(f'Test ROC-AUC  : {auc:.4f}')

    joblib.dump(pipe, MODEL_OUT)
    print(f'Saved trained pipeline to {MODEL_OUT}')


if __name__ == '__main__':
    main()
