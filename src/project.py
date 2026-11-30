"""Shared, reproducible analyses for the academic performance project (case 11)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "Students_Grading_Dataset.csv"
TARGET = "Final_Score"

REGRESSION_NUMERIC = [
    "Age", "Attendance (%)", "Midterm_Score", "Assignments_Avg", "Quizzes_Avg",
    "Participation_Score", "Projects_Score", "Study_Hours_per_Week",
    "Stress_Level (1-10)", "Sleep_Hours_per_Night",
]
REGRESSION_CATEGORICAL = [
    "Gender", "Department", "Extracurricular_Activities", "Internet_Access_at_Home",
    "Parent_Education_Level", "Family_Income_Level",
]
CLUSTER_FEATURES = [
    "Attendance (%)", "Midterm_Score", "Assignments_Avg",
    "Quizzes_Avg", "Participation_Score", "Projects_Score", "Study_Hours_per_Week",
    "Stress_Level (1-10)", "Sleep_Hours_per_Night",
]


def load_data() -> pd.DataFrame:
    """Load the full 5,000-row source file from the repository."""
    return pd.read_csv(DATA_PATH)


def prepare_regression(df: pd.DataFrame):
    """Build a leakage-safe sklearn pipeline and deterministic holdout metrics."""
    features = REGRESSION_NUMERIC + REGRESSION_CATEGORICAL
    X, y = df[features].copy(), df[TARGET].copy()
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric, REGRESSION_NUMERIC),
        ("categorical", categorical, REGRESSION_CATEGORICAL),
    ])
    model = Pipeline([("preprocess", prep), ("regression", LinearRegression())])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions),
    }
    return model, X_train, X_test, y_train, y_test, predictions, metrics


def prepare_gmm(df: pd.DataFrame, max_components: int = 10):
    """Select a mixture using BIC; exclude Final_Score and Grade from fitting."""
    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X = prep.fit_transform(df[CLUSTER_FEATURES])
    candidates = []
    for k in range(2, max_components + 1):
        mixture = GaussianMixture(
            n_components=k, covariance_type="full", random_state=42,
            n_init=3, reg_covar=1e-5,
        ).fit(X)
        labels = mixture.predict(X)
        score = silhouette_score(X, labels, sample_size=min(2000, len(X)), random_state=42)
        candidates.append({"components": k, "BIC": mixture.bic(X), "silhouette": score})
    scores = pd.DataFrame(candidates)
    best_k = int(scores.loc[scores["BIC"].idxmin(), "components"])
    best = GaussianMixture(
        n_components=best_k, covariance_type="full", random_state=42,
        n_init=5, reg_covar=1e-5,
    ).fit(X)
    return prep, X, scores, best, best.predict(X)


class TutorEnvironment:
    """Small pedagogical environment; transitions are illustrative assumptions."""

    ACTIONS = ("repaso_guiado", "ejercicios", "miniquiz")
    # Rows are score bands (low, middle, high); columns follow ACTIONS.
    # These response rates and costs are teaching assumptions, not causal estimates.
    ACTION_LIFTS = (
        (0.120, 0.075, 0.040),
        (0.060, 0.105, 0.070),
        (0.030, 0.060, 0.115),
    )
    ATTENDANCE_ACTION_FACTORS = (
        (1.00, 0.75, 0.60),
        (0.92, 1.00, 0.92),
        (0.82, 1.05, 1.05),
    )
    ACTION_COSTS = (0.018, 0.015, 0.012)

    def __init__(self, df: pd.DataFrame, seed: int = 42, horizon: int = 10):
        self.df = df
        self.rng = np.random.default_rng(seed)
        self.horizon = horizon
        self.step = 0
        self.score = 0.0
        self.attendance = 0.0

    @staticmethod
    def encode_state(score: float, attendance: float) -> tuple[int, int]:
        score_band = 0 if score < 60 else (1 if score < 75 else 2)
        attendance_band = 0 if attendance < 60 else (1 if attendance < 80 else 2)
        return score_band, attendance_band

    def reset(self) -> tuple[int, int]:
        row = self.df.iloc[int(self.rng.integers(0, len(self.df)))]
        baseline = row["Midterm_Score"]
        self.score = float(baseline if pd.notna(baseline) else self.df["Midterm_Score"].median())
        attendance = row["Attendance (%)"]
        self.attendance = float(attendance if pd.notna(attendance) else self.df["Attendance (%)"].median())
        self.step = 0
        return self.encode_state(self.score, self.attendance)

    def transition(self, action: int):
        before = self.score
        score_band, attendance_band = self.encode_state(self.score, self.attendance)
        lift = self.ACTION_LIFTS[score_band][action]
        lift *= self.ATTENDANCE_ACTION_FACTORS[attendance_band][action]
        effort_cost = self.ACTION_COSTS[action]
        # Progress has diminishing returns near 100; small noise represents uncertainty.
        self.score = float(np.clip(
            self.score + (100 - self.score) * lift + self.rng.normal(0, 1.4), 0, 100
        ))
        self.step += 1
        done = self.step >= self.horizon or self.score >= 95
        improvement = self.score - before
        reward = improvement / 10 - effort_cost
        return self.encode_state(self.score, self.attendance), float(reward), done


def train_sarsa(df: pd.DataFrame, episodes: int = 700, seed: int = 42):
    """Train tabular on-policy SARSA in the simulated tutoring environment."""
    env = TutorEnvironment(df, seed=seed)
    q = np.zeros((3, 3, len(env.ACTIONS)), dtype=float)
    alpha, gamma = 0.15, 0.90
    epsilon, epsilon_min, epsilon_decay = 1.0, 0.05, 0.992
    returns = []
    rng = np.random.default_rng(seed + 1)

    def choose(state, explore):
        if explore and rng.random() < epsilon:
            return int(rng.integers(len(env.ACTIONS)))
        return int(np.argmax(q[state[0], state[1]]))

    for _ in range(episodes):
        state = env.reset()
        action = choose(state, True)
        total = 0.0
        done = False
        while not done:
            next_state, reward, done = env.transition(action)
            total += reward
            if done:
                target = reward
                next_action = None
            else:
                next_action = choose(next_state, True)
                target = reward + gamma * q[next_state[0], next_state[1], next_action]
            q[state[0], state[1], action] += alpha * (target - q[state[0], state[1], action])
            state, action = next_state, next_action
        returns.append(total)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
    return q, pd.Series(returns, name="episode_return"), env


def plot_reward_curve(returns: pd.Series, window: int = 30):
    rolling = returns.rolling(window, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(returns, alpha=0.22, color="#8b9bb4", label="Retorno por episodio")
    ax.plot(rolling, color="#145da0", linewidth=2, label=f"Media móvil ({window})")
    ax.set(title="SARSA: evolución de la recompensa acumulada", xlabel="Episodio", ylabel="Recompensa")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig

