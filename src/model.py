"""
model.py
Train the Random Forest model and expose a win-probability helper.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.config import RF_PARAMS
from src.feature_engineering import matchup_features


def train_model(X: np.ndarray, y: np.ndarray) -> Pipeline:
    """
    Fit a Random Forest classifier (wrapped in a scaling pipeline).
    Prints cross-validated accuracy as a sanity check.
    """
    # Random Forest doesn't need scaling, but including it makes the pipeline
    # portable and consistent for any future estimator swaps.
    pipeline = Pipeline([
        ("rf", RandomForestClassifier(**RF_PARAMS)),
    ])
    pipeline.fit(X, y)

    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy", n_jobs=-1)
    print(f"5-fold CV accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    return pipeline


def predict_win_prob(
    model: Pipeline,
    t1_feats: dict,
    t2_feats: dict,
    round_num: int,
) -> float:
    """
    Return P(team1 beats team2) given a trained model.
    """
    x = matchup_features(t1_feats, t2_feats, round_num).reshape(1, -1)
    prob = model.predict_proba(x)[0, 1]   # class 1 = team1 wins
    return float(prob)


def get_feature_importances(model: Pipeline, feature_names: list[str]) -> dict:
    """Return {feature_name: importance} sorted descending."""
    rf = model.named_steps["rf"]
    importances = rf.feature_importances_
    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    return dict(pairs)
