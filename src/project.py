"""Funciones compartidas por los cuadernos del proyecto del caso 11.

Este módulo reúne la carga de datos y los tres enfoques del proyecto para que
los cuadernos se concentren en explicar el análisis y mostrar los resultados.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Rutas y variables del análisis
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Students_Grading_Dataset.csv"
TARGET = "Final_Score"

# La regresión usa datos disponibles antes de conocer la calificación final.
REGRESSION_NUMERIC = [
    "Age",
    "Attendance (%)",
    "Midterm_Score",
    "Assignments_Avg",
    "Quizzes_Avg",
    "Participation_Score",
    "Projects_Score",
    "Study_Hours_per_Week",
    "Stress_Level (1-10)",
    "Sleep_Hours_per_Night",
]

REGRESSION_CATEGORICAL = [
    "Gender",
    "Department",
    "Extracurricular_Activities",
    "Internet_Access_at_Home",
    "Parent_Education_Level",
    "Family_Income_Level",
]

# GMM excluye la nota final y Grade para no recibir la variable objetivo ni su
# versión categórica como entrada del modelo no supervisado.
CLUSTER_FEATURES = [
    "Attendance (%)",
    "Midterm_Score",
    "Assignments_Avg",
    "Quizzes_Avg",
    "Participation_Score",
    "Projects_Score",
    "Study_Hours_per_Week",
    "Stress_Level (1-10)",
    "Sleep_Hours_per_Night",
]


def load_data() -> pd.DataFrame:
    """Carga el CSV completo desde la carpeta de datos originales."""
    return pd.read_csv(DATA_PATH)


# 1. Aprendizaje supervisado: regresión lineal
# -----------------------------------------------------------------------------
def prepare_regression(df: pd.DataFrame):
    """Ajusta la regresión lineal y devuelve predicciones y métricas.

    Las imputaciones, el escalado y la codificación se ajustan dentro del
    pipeline después de dividir los datos. Así, la prueba no influye en el
    preprocesamiento del entrenamiento.
    """
    feature_columns = REGRESSION_NUMERIC + REGRESSION_CATEGORICAL
    X = df[feature_columns].copy()
    y = df[TARGET].copy()

    # Para números: mediana y estandarización. Para categorías: moda y one-hot.
    numeric_steps = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_steps = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_steps, REGRESSION_NUMERIC),
            ("categorical", categorical_steps, REGRESSION_CATEGORICAL),
        ]
    )

    # LinearRegression estima los coeficientes por mínimos cuadrados.
    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regression", LinearRegression()),
        ]
    )

    # Se reserva una quinta parte para evaluar datos que el modelo no vio.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # Las tres métricas describen el error en puntos de calificación y el
    # rendimiento respecto a una referencia constante basada en el promedio.
    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions),
    }

    return model, X_train, X_test, y_train, y_test, predictions, metrics


# 2. Aprendizaje no supervisado: Gaussian Mixture Models
# -----------------------------------------------------------------------------
def prepare_gmm(df: pd.DataFrame, max_components: int = 10):
    """Compara GMM de 2 a *max_components* grupos y selecciona por BIC.

    GMM solo recibe nueve variables numéricas de rendimiento y hábitos. La
    imputación por mediana y el escalado se aplican antes del ajuste porque
    todas las observaciones participan en este análisis no supervisado.
    """
    preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = preprocessor.fit_transform(df[CLUSTER_FEATURES])

    candidate_results = []
    for component_count in range(2, max_components + 1):
        candidate = GaussianMixture(
            n_components=component_count,
            covariance_type="full",
            random_state=42,
            n_init=3,
            reg_covar=1e-5,
        )
        candidate.fit(X_scaled)
        labels = candidate.predict(X_scaled)

        # Silhouette se calcula en una muestra para limitar el tiempo de cómputo.
        silhouette = silhouette_score(
            X_scaled,
            labels,
            sample_size=min(2_000, len(X_scaled)),
            random_state=42,
        )
        candidate_results.append(
            {
                "components": component_count,
                "BIC": candidate.bic(X_scaled),
                "silhouette": silhouette,
            }
        )

    scores = pd.DataFrame(candidate_results)
    best_component_count = int(scores.loc[scores["BIC"].idxmin(), "components"])

    # Se repite el ajuste del número de grupos elegido con más inicializaciones.
    best_model = GaussianMixture(
        n_components=best_component_count,
        covariance_type="full",
        random_state=42,
        n_init=5,
        reg_covar=1e-5,
    )
    best_model.fit(X_scaled)
    labels = best_model.predict(X_scaled)

    return preprocessor, X_scaled, scores, best_model, labels


# 3. Aprendizaje por refuerzo: entorno simulado y SARSA
# -----------------------------------------------------------------------------
class TutorEnvironment:
    """Simulación didáctica de un tutor que propone una actividad de refuerzo.

    Las tasas de mejora y costos son supuestos escritos para este proyecto.
    No estiman el efecto causal de tutorías reales.
    """

    ACTIONS = ("repaso_guiado", "ejercicios", "miniquiz")

    # Filas: nota baja, media y alta. Columnas: las acciones en el orden anterior.
    ACTION_LIFTS = (
        (0.120, 0.075, 0.040),
        (0.060, 0.105, 0.070),
        (0.030, 0.060, 0.115),
    )

    # Cada fila representa asistencia baja, media y alta; cada columna, acción.
    ATTENDANCE_ACTION_FACTORS = (
        (1.00, 0.75, 0.60),
        (0.92, 1.00, 0.92),
        (0.82, 1.05, 1.05),
    )

    ACTION_COSTS = (0.018, 0.015, 0.012)

    def __init__(
        self,
        df: pd.DataFrame,
        seed: int = 42,
        horizon: int = 10,
    ):
        self.df = df
        self.rng = np.random.default_rng(seed)
        self.horizon = horizon
        self.step_number = 0
        self.score = 0.0
        self.attendance = 0.0

    @staticmethod
    def encode_state(score: float, attendance: float) -> tuple[int, int]:
        """Convierte nota y asistencia en bandas que el agente puede consultar."""
        score_band = 0 if score < 60 else (1 if score < 75 else 2)
        attendance_band = 0 if attendance < 60 else (1 if attendance < 80 else 2)
        return score_band, attendance_band

    def reset(self) -> tuple[int, int]:
        """Inicia un episodio con el parcial y asistencia de un registro elegido."""
        row_number = int(self.rng.integers(0, len(self.df)))
        student = self.df.iloc[row_number]

        # Si un valor inicial falta, se usa la mediana de esa columna.
        midterm = student["Midterm_Score"]
        attendance = student["Attendance (%)"]
        self.score = float(
            midterm if pd.notna(midterm) else self.df["Midterm_Score"].median()
        )
        self.attendance = float(
            attendance
            if pd.notna(attendance)
            else self.df["Attendance (%)"].median()
        )
        self.step_number = 0

        return self.encode_state(self.score, self.attendance)

    def transition(self, action: int):
        """Aplica una acción y devuelve estado siguiente, recompensa y fin."""
        score_before = self.score
        score_band, attendance_band = self.encode_state(self.score, self.attendance)

        # La mejora depende de la nota y asistencia actuales y de la actividad.
        expected_lift = self.ACTION_LIFTS[score_band][action]
        expected_lift *= self.ATTENDANCE_ACTION_FACTORS[attendance_band][action]
        effort_cost = self.ACTION_COSTS[action]

        # La mejora se reduce al acercarse a 100. El ruido representa variación.
        random_change = self.rng.normal(0, 1.4)
        self.score = float(
            np.clip(self.score + (100 - self.score) * expected_lift + random_change, 0, 100)
        )
        self.step_number += 1

        # El episodio termina por alcanzar la meta o agotar el número de pasos.
        done = self.step_number >= self.horizon or self.score >= 95

        # La recompensa premia una mejora simulada y descuenta el costo de esfuerzo.
        improvement = self.score - score_before
        reward = improvement / 10 - effort_cost
        next_state = self.encode_state(self.score, self.attendance)

        return next_state, float(reward), done


def train_sarsa(
    df: pd.DataFrame,
    episodes: int = 700,
    seed: int = 42,
):
    """Entrena SARSA tabular y devuelve tabla Q, retornos y entorno.

    SARSA actualiza Q(s, a) usando la acción siguiente seleccionada por la
    política actual. Esa actualización hace que el método sea on-policy.
    """
    environment = TutorEnvironment(df, seed=seed)
    q_values = np.zeros((3, 3, len(environment.ACTIONS)), dtype=float)

    learning_rate = 0.15
    discount_factor = 0.90
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.992
    rng = np.random.default_rng(seed + 1)
    episode_returns = []

    def choose_action(state: tuple[int, int], explore: bool) -> int:
        """Usa epsilon-greedy: explora a veces y si no elige el mejor Q actual."""
        if explore and rng.random() < epsilon:
            return int(rng.integers(len(environment.ACTIONS)))
        return int(np.argmax(q_values[state[0], state[1]]))

    for _episode in range(episodes):
        state = environment.reset()
        action = choose_action(state, explore=True)
        total_reward = 0.0
        done = False

        while not done:
            next_state, reward, done = environment.transition(action)
            total_reward += reward

            if done:
                # Al terminar no existe una acción siguiente que se deba estimar.
                target = reward
                next_action = None
            else:
                next_action = choose_action(next_state, explore=True)
                target = (
                    reward
                    + discount_factor
                    * q_values[next_state[0], next_state[1], next_action]
                )

            # Q <- Q + alpha * (objetivo - Q actual)
            old_value = q_values[state[0], state[1], action]
            q_values[state[0], state[1], action] = old_value + learning_rate * (
                target - old_value
            )

            state = next_state
            if next_action is not None:
                action = next_action

        episode_returns.append(total_reward)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    returns = pd.Series(episode_returns, name="episode_return")
    return q_values, returns, environment


def plot_reward_curve(returns: pd.Series, window: int = 30):
    """Dibuja la recompensa por episodio y su promedio móvil."""
    rolling_average = returns.rolling(window, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(
        returns,
        alpha=0.22,
        color="#8b9bb4",
        label="Retorno por episodio",
    )
    ax.plot(
        rolling_average,
        color="#145da0",
        linewidth=2,
        label=f"Media móvil ({window})",
    )
    ax.set(
        title="SARSA: evolución de la recompensa acumulada",
        xlabel="Episodio",
        ylabel="Recompensa",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()

    return fig
