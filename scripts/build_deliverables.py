"""Genera las figuras, el informe y la presentación del caso 11.

Ejecutar desde cualquier carpeta con: python scripts/build_deliverables.py
Los resultados y las figuras se guardan dentro de docs/.
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm, inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from src.project import (
    CLUSTER_FEATURES,
    load_data,
    prepare_gmm,
    prepare_regression,
    train_sarsa,
)


# -----------------------------------------------------------------------------
# Identidad visual y ejecución reproducible de los tres análisis
# -----------------------------------------------------------------------------
DOCS = ROOT / "docs"
FIGURES = DOCS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

NAVY = "#19324A"
BLUE = "#2878A5"
TEAL = "#218C82"
GOLD = "#E2AD51"
PAPER = "#F5F6F2"
INK = "#263747"
MUTED = "#657786"
PALE_BLUE = "#E6EEF3"
WHITE = "#FFFFFF"

sns.set_theme(style="whitegrid", font="DejaVu Sans", rc={"axes.titleweight": "bold"})
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#D6DEE3",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 9,
})


def load_fonts() -> tuple[str, str]:
    """Usa Arial de Windows para que el español se vea bien en los PDF."""
    regular = Path("C:/Windows/Fonts/arial.ttf")
    bold = Path("C:/Windows/Fonts/arialbd.ttf")
    if regular.exists() and bold.exists():
        pdfmetrics.registerFont(TTFont("ProyectoArial", str(regular)))
        pdfmetrics.registerFont(TTFont("ProyectoArialBold", str(bold)))
        return "ProyectoArial", "ProyectoArialBold"
    return "Helvetica", "Helvetica-Bold"


BODY_FONT, BOLD_FONT = load_fonts()
DATA = load_data()
_, _, X_test, _, y_test, y_pred, REG_METRICS = prepare_regression(DATA)
_, _, GMM_SCORES, gmm_model, cluster_labels = prepare_gmm(DATA)
q_values, episode_returns, _ = train_sarsa(DATA, episodes=700, seed=42)


def summarize_results() -> dict:
    """Prepara cifras compartidas por los gráficos, el informe y las diapositivas."""
    chosen = GMM_SCORES.loc[GMM_SCORES["components"] == gmm_model.n_components].iloc[0]
    cluster_sizes = pd.Series(cluster_labels).value_counts().sort_index()
    cluster_frame = DATA[CLUSTER_FEATURES].copy()
    cluster_frame["Componente"] = cluster_labels
    medians = cluster_frame.groupby("Componente").median(numeric_only=True)
    final_correlations = DATA[[
        "Final_Score", "Midterm_Score", "Attendance (%)", "Assignments_Avg", "Study_Hours_per_Week"
    ]].corr(numeric_only=True)["Final_Score"]
    return {
        "rows": len(DATA),
        "columns": len(DATA.columns),
        "numeric": len(DATA.select_dtypes(include="number").columns),
        "categorical": len(DATA.select_dtypes(exclude="number").columns),
        "duplicates": int(DATA.duplicated().sum()),
        "missing_total": int(DATA.isna().sum().sum()),
        "missing_attendance": int(DATA["Attendance (%)"].isna().sum()),
        "missing_assignments": int(DATA["Assignments_Avg"].isna().sum()),
        "missing_parent_education": int(DATA["Parent_Education_Level"].isna().sum()),
        "mae": float(REG_METRICS["MAE"]),
        "rmse": float(REG_METRICS["RMSE"]),
        "r2": float(REG_METRICS["R2"]),
        "k": int(gmm_model.n_components),
        "bic": float(chosen["BIC"]),
        "silhouette": float(chosen["silhouette"]),
        "cluster_sizes": cluster_sizes.tolist(),
        "cluster_sizes_text": " · ".join(f"{int(n):,}" for n in cluster_sizes),
        "profile_medians": medians,
        "corr_midterm": float(final_correlations["Midterm_Score"]),
        "corr_attendance": float(final_correlations["Attendance (%)"]),
        "corr_assignments": float(final_correlations["Assignments_Avg"]),
        "corr_study": float(final_correlations["Study_Hours_per_Week"]),
        "return_first": float(episode_returns.iloc[:50].mean()),
        "return_last": float(episode_returns.iloc[-50:].mean()),
    }


RESULTS = summarize_results()


# -----------------------------------------------------------------------------
# Figuras reutilizadas por los dos PDF
# -----------------------------------------------------------------------------
def save_figure(fig, name: str) -> Path:
    path = FIGURES / name
    fig.savefig(path, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def make_figures() -> None:
    """Construye gráficos claros con los datos y las salidas actuales."""
    missing = DATA.isna().sum().loc[lambda values: values > 0].sort_values()
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    labels = {
        "Attendance (%)": "Asistencia (%)",
        "Assignments_Avg": "Promedio de tareas",
        "Parent_Education_Level": "Educación parental",
    }
    ax.barh([labels.get(name, name) for name in missing.index], missing.values, color=BLUE)
    ax.set_title("Datos faltantes en el archivo de origen", loc="left", color=NAVY, pad=12)
    ax.set_xlabel("Registros sin valor")
    ax.grid(axis="x", alpha=.2)
    ax.grid(axis="y", visible=False)
    for y, value in enumerate(missing.values):
        ax.text(value + max(missing.values) * .015, y, f"{value:,}", va="center", color=INK)
    save_figure(fig, "valores_faltantes.png")

    # Cinco distribuciones y una matriz de correlación para resumir el EDA.
    columns = [
        ("Attendance (%)", "Asistencia (%)"),
        ("Midterm_Score", "Nota parcial"),
        ("Final_Score", "Nota final"),
        ("Assignments_Avg", "Promedio de tareas"),
        ("Study_Hours_per_Week", "Horas de estudio / semana"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.7))
    for ax, (column, title) in zip(axes.flat, columns):
        sns.histplot(DATA[column], bins=18, color=BLUE, ax=ax, edgecolor="white")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("")
        ax.set_ylabel("Frecuencia")
    axes.flat[-1].axis("off")
    fig.suptitle("Distribuciones de variables clave", x=.04, ha="left", color=NAVY, fontsize=14, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, .94))
    save_figure(fig, "distribuciones.png")

    corr_columns = [
        "Attendance (%)", "Midterm_Score", "Final_Score", "Assignments_Avg",
        "Quizzes_Avg", "Study_Hours_per_Week", "Sleep_Hours_per_Night",
    ]
    corr_labels = ["Asistencia", "Parcial", "Final", "Tareas", "Quizzes", "Estudio", "Sueño"]
    corr = DATA[corr_columns].corr().set_axis(corr_labels, axis="index").set_axis(corr_labels, axis="columns")
    fig, ax = plt.subplots(figsize=(7.1, 5.6))
    sns.heatmap(
        corr, cmap="vlag", vmin=-1, vmax=1, center=0, square=True,
        annot=True, fmt=".2f", annot_kws={"size": 8},
        cbar_kws={"shrink": .76, "label": "Correlación de Pearson"}, ax=ax,
    )
    ax.set_title("Correlaciones entre variables numéricas", loc="left", color=NAVY, pad=12)
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    fig.tight_layout()
    save_figure(fig, "correlaciones.png")

    # Un único panel mantiene el resumen del EDA junto y evita partirlo entre páginas.
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.5, 1]})
    for ax, image_name in zip(axes, ["distribuciones.png", "correlaciones.png"]):
        ax.imshow(plt.imread(FIGURES / image_name))
        ax.axis("off")
    fig.suptitle("Distribuciones y relaciones de variables clave", x=.04, ha="left", color=NAVY, fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, .94), w_pad=.4)
    save_figure(fig, "eda_resumen.png")

    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    ax.scatter(y_test, y_pred, alpha=.37, s=17, color=BLUE, edgecolors="none")
    low, high = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    ax.plot([low, high], [low, high], color=TEAL, linestyle="--", linewidth=2, label="Estimación perfecta")
    ax.set(xlabel="Nota final observada", ylabel="Nota final predicha")
    ax.set_title("Predicción frente a observación", loc="left", color=NAVY, pad=12)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=.2)
    fig.tight_layout()
    save_figure(fig, "regresion_prueba.png")

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(GMM_SCORES["components"], GMM_SCORES["BIC"], marker="o", color=BLUE, linewidth=2.5)
    ax.scatter([RESULTS["k"]], [RESULTS["bic"]], color=GOLD, edgecolor=NAVY, s=100, zorder=3, label=f"Elegido: K={RESULTS['k']}")
    ax.set(xlabel="Número de componentes (K)", ylabel="BIC · menor es preferible")
    ax.set_title("Selección de complejidad para GMM", loc="left", color=NAVY, pad=12)
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.tight_layout()
    save_figure(fig, "gmm_bic.png")

    profile_columns = ["Attendance (%)", "Midterm_Score", "Assignments_Avg", "Study_Hours_per_Week"]
    profile_labels = ["Asistencia", "Parcial", "Tareas", "Horas de estudio"]
    profile = RESULTS["profile_medians"][profile_columns].copy()
    profile.columns = profile_labels
    # Escalado 0–1 dentro de cada indicador para que las unidades sean comparables.
    normalized = (profile - profile.min()) / (profile.max() - profile.min()).replace(0, 1)
    fig, ax = plt.subplots(figsize=(7.3, 4.5))
    sns.heatmap(normalized.T, cmap="crest", vmin=0, vmax=1, annot=True, fmt=".2f", linewidths=1,
                cbar_kws={"label": "Posición relativa entre componentes"}, ax=ax)
    ax.set_title("Perfiles GMM · medianas reescaladas", loc="left", color=NAVY, pad=12)
    ax.set_xlabel("Componente (etiqueta arbitraria)")
    ax.set_ylabel("")
    fig.tight_layout()
    save_figure(fig, "gmm_perfiles.png")

    fig, ax = plt.subplots(figsize=(7.3, 3.7))
    smoothed = episode_returns.rolling(30, min_periods=1).mean()
    ax.plot(episode_returns.index + 1, episode_returns, color="#9CB4C5", alpha=.45, linewidth=.8, label="Episodio")
    ax.plot(smoothed.index + 1, smoothed, color=BLUE, linewidth=2.5, label="Promedio móvil · 30")
    ax.set(xlabel="Episodio", ylabel="Recompensa acumulada simulada")
    ax.set_title("Entrenamiento SARSA", loc="left", color=NAVY, pad=12)
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.tight_layout()
    save_figure(fig, "sarsa_recompensa.png")

    # La política final ayuda a explicar qué acción elige Q en cada estado.
    actions = ["Repaso", "Ejercicios", "Miniquiz"]
    policy = np.argmax(q_values, axis=2)
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    action_colors = [BLUE, TEAL, GOLD]
    for score_band in range(3):
        for attendance_band in range(3):
            action_id = policy[score_band, attendance_band]
            ax.add_patch(plt.Rectangle((attendance_band, score_band), 1, 1,
                                       color=action_colors[action_id], alpha=.9))
            ax.text(attendance_band + .5, score_band + .5, actions[action_id],
                    color="white" if action_id != 2 else NAVY, ha="center", va="center", weight="bold", fontsize=9)
    ax.set(xlim=(0, 3), ylim=(3, 0), xticks=[.5, 1.5, 2.5],
           xticklabels=["Baja", "Media", "Alta"], yticks=[.5, 1.5, 2.5],
           yticklabels=["Baja", "Media", "Alta"], xlabel="Banda de asistencia", ylabel="Banda de nota")
    ax.set_title("Política final aprendida · simulación", loc="left", color=NAVY, pad=12)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    save_figure(fig, "sarsa_politica.png")

    # Portada vectorial propia: una secuencia de datos que llega a una decisión.
    fig, ax = plt.subplots(figsize=(10, 3.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
    for x, label, color in [(0.5, "DATOS", BLUE), (3.6, "MODELOS", TEAL), (6.7, "APOYO", GOLD)]:
        ax.add_patch(plt.Circle((x + 1, 1.55), .62, color=color, alpha=.95))
        ax.text(x + 1, 1.55, label, color="white" if color != GOLD else NAVY,
                fontsize=10, weight="bold", ha="center", va="center")
    ax.annotate("", xy=(3.55, 1.55), xytext=(2.3, 1.55), arrowprops={"arrowstyle": "->", "lw": 2, "color": MUTED})
    ax.annotate("", xy=(6.65, 1.55), xytext=(5.4, 1.55), arrowprops={"arrowstyle": "->", "lw": 2, "color": MUTED})
    for x, y in [(8.5, .55), (8.9, 1.2), (9.4, 1.85), (8.65, 2.45), (9.45, .65)]:
        ax.add_patch(plt.Circle((x, y), .045, color=BLUE, alpha=.45))
    save_figure(fig, "portada_concepto.png")


# -----------------------------------------------------------------------------
# Estilos, tablas y elementos del informe
# -----------------------------------------------------------------------------
def report_styles() -> dict:
    return {
        "title": ParagraphStyle("ReportTitle", fontName=BOLD_FONT, fontSize=27, leading=32, textColor=colors.HexColor(NAVY), alignment=TA_LEFT, spaceAfter=10),
        "subtitle": ParagraphStyle("ReportSubtitle", fontName=BODY_FONT, fontSize=13, leading=19, textColor=colors.HexColor(MUTED), spaceAfter=8),
        "h1": ParagraphStyle("ReportH1", fontName=BOLD_FONT, fontSize=18, leading=23, textColor=colors.HexColor(NAVY), spaceBefore=2, spaceAfter=9, keepWithNext=True),
        "h2": ParagraphStyle("ReportH2", fontName=BOLD_FONT, fontSize=11.5, leading=15, textColor=colors.HexColor(TEAL), spaceBefore=7, spaceAfter=5, keepWithNext=True),
        "body": ParagraphStyle("ReportBody", fontName=BODY_FONT, fontSize=9.2, leading=13.4, textColor=colors.HexColor(INK), spaceAfter=6),
        "small": ParagraphStyle("ReportSmall", fontName=BODY_FONT, fontSize=7.8, leading=10.3, textColor=colors.HexColor(MUTED), spaceAfter=4),
        "bullet": ParagraphStyle("ReportBullet", fontName=BODY_FONT, fontSize=9, leading=13, leftIndent=13, firstLineIndent=-8, textColor=colors.HexColor(INK), spaceAfter=4),
        "center": ParagraphStyle("ReportCenter", fontName=BODY_FONT, fontSize=10, leading=15, textColor=colors.HexColor(MUTED), alignment=TA_CENTER),
    }


STYLES = report_styles()


def para(text: str, style: str = "body", markup: bool = False) -> Paragraph:
    return Paragraph(text if markup else escape(str(text)), STYLES[style])


def report_table(rows: list[list], widths: list[float], font_size: float = 8.2, header: bool = True) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("FONTNAME", (0, 0), (-1, -1), BODY_FONT),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 2.2),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#D5DEE4")),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, colors.HexColor(PAPER)]),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        commands += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), BOLD_FONT),
        ]
    table.setStyle(TableStyle(commands))
    return table


def page_decor(canvas_obj, doc) -> None:
    """Dibuja un encabezado y pie discretos en las páginas interiores."""
    if doc.page == 1:
        return
    width, height = A4
    canvas_obj.saveState()
    canvas_obj.setFillColor(colors.HexColor(NAVY))
    canvas_obj.rect(0, height - .38 * inch, width, .38 * inch, fill=1, stroke=0)
    canvas_obj.setFont(BODY_FONT, 8)
    canvas_obj.setFillColor(colors.HexColor(MUTED))
    canvas_obj.drawString(1.8 * cm, .8 * cm, "LI22 · Machine Learning · Escenario 11")
    canvas_obj.drawRightString(width - 1.8 * cm, .8 * cm, f"{doc.page}")
    canvas_obj.restoreState()


def build_report() -> None:
    """Arma un informe con capítulos breves, figuras y referencias."""
    path = DOCS / "informe_final.pdf"
    doc = SimpleDocTemplate(
        str(path), pagesize=A4, rightMargin=1.8 * cm, leftMargin=1.8 * cm,
        topMargin=1.55 * cm, bottomMargin=1.45 * cm,
        title="Rendimiento académico · LI22 · Escenario 11",
        author="JIMENEZ CAMACHO RAUL",
    )
    story = []

    # Portada
    story += [Spacer(1, 1.15 * cm), para("LI22 · PROYECTO DE MACHINE LEARNING", "h2"),
              para("Rendimiento<br/>académico", "title", markup=True),
              para("Tres perspectivas: estimar, descubrir perfiles y aprender a elegir apoyos", "subtitle"),
              Spacer(1, .55 * cm), Image(str(FIGURES / "portada_concepto.png"), width=17.3 * cm, height=5.2 * cm),
              Spacer(1, .45 * cm), para("INFORME FINAL", "h2"),
              report_table([
                  ["Estudiante", "JIMENEZ CAMACHO RAUL"],
                  ["Escenario", "11 · Rendimiento y apoyo académico"],
                  ["Dataset", "Students Grading Dataset · 5.000 registros"],
                  ["Métodos", "Regresión lineal · GMM · SARSA"],
              ], [4.0 * cm, 13.2 * cm], font_size=9, header=False),
              Spacer(1, .45 * cm), para("Universidad del Valle · 2026", "center"), PageBreak()]

    # 1. Propósito y dataset
    story += [para("01 · Pregunta y datos", "h1"),
              para("¿Qué puede decirnos un conjunto de registros académicos sobre el rendimiento y las formas de apoyo? El trabajo responde a esa pregunta desde tres tareas distintas: predecir una nota continua, describir grupos sin usar una etiqueta y entrenar una política secuencial en una simulación."),
              para("Tres objetivos", "h2"),
              report_table([
                  ["Enfoque", "Pregunta", "Salida"],
                  ["Regresión lineal", "¿Qué tan cerca se estima Final_Score?", "Predicción numérica"],
                  ["GMM", "¿Qué perfiles aparecen sin conocer la nota final?", "Componentes probabilísticos"],
                  ["SARSA", "¿Qué actividad conviene probar en cada estado simulado?", "Política estado–acción"],
              ], [3.2 * cm, 7.3 * cm, 6.7 * cm], font_size=7.9),
              para("Revisión del dataset", "h2"),
              para(f"Students Grading Dataset tiene {RESULTS['rows']:,} filas y {RESULTS['columns']} columnas: {RESULTS['numeric']} numéricas y {RESULTS['categorical']} categóricas. Cumple el mínimo de 5.000 registros, 13 variables, 10 numéricas y 3 categóricas indicado en la guía. Se utilizó el CSV completo; el CSV reducido ya presente en el repositorio se conservó como referencia."),
              report_table([
                  ["Comprobación", "Resultado"],
                  ["Filas / columnas", f"{RESULTS['rows']:,} / {RESULTS['columns']}"],
                  ["Tipos de variables", f"{RESULTS['numeric']} numéricas · {RESULTS['categorical']} categóricas"],
                  ["Duplicados completos", str(RESULTS["duplicates"])],
                  ["Valores ausentes", f"{RESULTS['missing_total']:,} en total"],
              ], [6.0 * cm, 11.2 * cm], font_size=8.5),
              para("El publicador afirma que son registros reales de un proveedor educativo privado, pero también declara haber añadido sesgo y enmascarado algunas columnas. No se aporta aquí documentación independiente del muestreo ni evidencia de representatividad. Por ello, se tratan como una muestra exploratoria y no como descripción de una institución o población general. La selección final debe confirmarse con el docente según el requisito de reserva."),
              para("Fuente y trazabilidad", "h2"),
              para("El dataset se atribuye a Mahmoud Elhemaly en Kaggle; el proyecto también conserva la referencia de una copia espejo en GitHub en data/raw/SOURCE.md. Las ligas y la nota de procedencia se incluyen al final del informe."),
              PageBreak()]

    # Diccionario de las 23 columnas solicitado por la guía del curso.
    variable_meanings = {
        "Student_ID": "Identificador del registro; se excluye como predictor.",
        "First_Name": "Nombre; dato identificador, excluido del modelo.",
        "Last_Name": "Apellido; dato identificador, excluido del modelo.",
        "Email": "Correo; dato personal identificador, excluido del modelo.",
        "Gender": "Categoría demográfica; predictor categórico.",
        "Age": "Edad en años; predictor numérico.",
        "Department": "Área académica; predictor categórico.",
        "Attendance (%)": "Porcentaje de asistencia; predictor numérico.",
        "Midterm_Score": "Puntuación parcial; predictor y estado inicial de SARSA.",
        "Final_Score": "Calificación final; objetivo de regresión, excluida de GMM.",
        "Assignments_Avg": "Promedio de tareas; predictor numérico.",
        "Quizzes_Avg": "Promedio de cuestionarios; predictor numérico.",
        "Participation_Score": "Puntuación de participación; predictor numérico.",
        "Projects_Score": "Puntuación de proyectos; predictor numérico.",
        "Total_Score": "Puntuación agregada; se excluye por fuga del objetivo.",
        "Grade": "Categoría derivada de la nota; excluida por fuga del objetivo.",
        "Study_Hours_per_Week": "Horas de estudio por semana; predictor numérico.",
        "Extracurricular_Activities": "Participación extracurricular; predictor categórico.",
        "Internet_Access_at_Home": "Acceso a internet en el hogar; predictor categórico.",
        "Parent_Education_Level": "Nivel educativo de padres o tutores; predictor categórico.",
        "Family_Income_Level": "Categoría de ingresos familiares; predictor categórico.",
        "Stress_Level (1-10)": "Nivel declarado de estrés en escala 1–10; predictor numérico.",
        "Sleep_Hours_per_Night": "Horas de sueño por noche; predictor numérico.",
    }
    variable_rows = [["Variable", "Tipo", "Descripción y uso"]]
    for column in DATA.columns:
        data_type = "Numérica" if pd.api.types.is_numeric_dtype(DATA[column]) else "Categórica / texto"
        variable_rows.append([column, data_type, variable_meanings[column]])
    story += [para("02 · Variables y significado", "h1"),
              para("El archivo original contiene 23 columnas. Esta tabla conserva los nombres originales para que sea fácil relacionarla con el código; las identificaciones personales no pasan al modelo ni al CSV procesado."),
              report_table(variable_rows, [4.0 * cm, 3.0 * cm, 10.2 * cm], font_size=7.5),
              PageBreak()]

    # 3. EDA y calidad de los datos
    story += [para("03 · Explorar antes de modelar", "h1"),
              para("Primero se revisaron tipos, faltantes, duplicados, estadística descriptiva, distribuciones y correlaciones. Las gráficas describen esta muestra; una correlación no demuestra que una variable cause otra."),
              para("Estadísticas de algunos indicadores", "h2"),
              report_table(
                  [["Variable", "Media", "Mediana", "Desv. estándar"]]
                  + [[label, f"{DATA[column].mean():.2f}", f"{DATA[column].median():.2f}", f"{DATA[column].std():.2f}"]
                     for column, label in [
                         ("Attendance (%)", "Asistencia (%)"),
                         ("Midterm_Score", "Nota parcial"),
                         ("Final_Score", "Nota final"),
                         ("Assignments_Avg", "Promedio de tareas"),
                         ("Study_Hours_per_Week", "Horas de estudio / semana"),
                     ]],
                  [6.2 * cm, 3.2 * cm, 3.2 * cm, 4.8 * cm], font_size=7.7,
              ),
              Image(str(FIGURES / "valores_faltantes.png"), width=13.0 * cm, height=6.4 * cm),
              para(f"El archivo contiene {RESULTS['missing_attendance']} faltantes en asistencia, {RESULTS['missing_assignments']} en tareas y {RESULTS['missing_parent_education']} en educación parental. En la preparación, la mediana o la moda se calcula con los datos de entrenamiento dentro del pipeline de regresión." , "small"),
              Image(str(FIGURES / "eda_resumen.png"), width=17.0 * cm, height=7.0 * cm),
              para(f"Correlación de Pearson con Final_Score: parcial r={RESULTS['corr_midterm']:.3f}; asistencia r={RESULTS['corr_attendance']:.3f}; tareas r={RESULTS['corr_assignments']:.3f}; horas de estudio r={RESULTS['corr_study']:.3f}. Las asociaciones son muy débiles en esta muestra y anticipan el bajo poder predictivo de la regresión lineal.", "small"),
              PageBreak()]

    # 4. Preparación y modelo supervisado
    story += [para("04 · Preparación y regresión lineal", "h1"),
              para("El modelo supervisado usa como objetivo Final_Score. Para evitar fuga de información se retiraron Student_ID, nombre, correo, Total_Score y Grade. La partición aleatoria y reproducible reservó 80% para entrenamiento (4.000 filas) y 20% para prueba (1.000)."),
              report_table([
                  ["Paso", "Tratamiento"],
                  ["Variables numéricas", "Mediana para faltantes; estandarización"],
                  ["Variables categóricas", "Moda para faltantes; codificación one-hot"],
                  ["Evaluación", "Conjunto de prueba separado; random_state=42"],
                  ["Implementación", "Pipeline de scikit-learn: transforma y ajusta sin filtrar prueba"],
              ], [4.5 * cm, 12.7 * cm], font_size=8.4),
              para("Modelo y métricas", "h2"),
              para("La regresión estima ŷ = β₀ + Σⱼ βⱼxⱼ minimizando la suma de errores cuadrados en el entrenamiento. MAE es el error absoluto promedio en puntos; RMSE penaliza más los errores grandes; R² compara con la predicción constante de la media."),
              report_table([
                  ["MAE", "RMSE", "R²", "Lectura"],
                  [f"{RESULTS['mae']:.2f}", f"{RESULTS['rmse']:.2f}", f"{RESULTS['r2']:.3f}", "R² < 0: peor que la referencia media en esta prueba"],
              ], [2.3 * cm, 2.6 * cm, 2.2 * cm, 10.1 * cm], font_size=8.4),
              Image(str(FIGURES / "regresion_prueba.png"), width=12.0 * cm, height=8.8 * cm),
              para("MAE cercano a 15 puntos y R² negativo indican que este modelo no estima con precisión suficiente para decisiones individuales. La división es aleatoria, no temporal; las asociaciones entre predictores y nota no deben interpretarse como efectos causales.", "small"),
              PageBreak()]

    # 4. Agrupamiento
    story += [para("05 · Perfiles exploratorios con GMM", "h1"),
              para("Gaussian Mixture Model representa los datos como una mezcla p(x)=ΣₖπₖN(x|μₖ,Σₖ). El algoritmo EM estima los pesos, medias y covarianzas a partir de pertenencias probabilísticas. Se utilizaron nueve variables numéricas: asistencia, parcial, tareas, quizzes, participación, proyectos, horas de estudio, estrés y sueño."),
              para("Final_Score y Grade quedan excluidos de GMM. Se compararon K=2…10 mediante BIC; se seleccionó el valor menor. Se estandarizaron variables, se imputaron faltantes por mediana y se usó covarianza completa, semilla 42 y regularización 1e−5. La comparación tuvo 3 inicializaciones; el modelo elegido, 5. Silhouette se calculó en una muestra de hasta 2.000 filas."),
              Image(str(FIGURES / "gmm_bic.png"), width=13.6 * cm, height=7.7 * cm),
              report_table([
                  ["K elegido", "BIC", "Silhouette", "Tamaño de componentes (en orden de etiqueta)"],
                  [str(RESULTS["k"]), f"{RESULTS['bic']:.1f}", f"{RESULTS['silhouette']:.3f}", RESULTS["cluster_sizes_text"]],
              ], [2.4 * cm, 3.0 * cm, 3.0 * cm, 8.8 * cm], font_size=8.1),
              Image(str(FIGURES / "gmm_perfiles.png"), width=12.2 * cm, height=7.6 * cm),
              para("La silhouette de aproximadamente cero indica componentes con amplio solapamiento. El mapa compara medianas normalizadas dentro de cada variable; no muestra efectos ni categorías reales. El agrupamiento sirve para describir la muestra, no para etiquetar estudiantes.", "small"),
              PageBreak()]

    # 5. Aprendizaje por refuerzo
    action_names = ["Repaso guiado", "Ejercicios", "Miniquiz"]
    policy_ids = np.argmax(q_values, axis=2)
    state_names = ["Baja", "Media", "Alta"]
    policy_rows = [["Nota \\ Asistencia", "Baja", "Media", "Alta"]]
    for score_band, score_name in enumerate(state_names):
        policy_rows.append([score_name] + [action_names[policy_ids[score_band, a]] for a in range(3)])
    story += [para("06 · Tutor simulado con SARSA", "h1"),
              para("SARSA es un método tabular on-policy. Actualiza Q(s,a) ← Q(s,a)+α[r+γQ(s′,a′)−Q(s,a)]; la siguiente acción a′ se elige con la misma política epsilon-greedy que se está entrenando."),
              report_table([
                  ["Elemento", "Definición en esta simulación"],
                  ["Estado", "3 bandas de nota parcial (<60, 60–74, ≥75) × 3 de asistencia (<60%, 60–79%, ≥80%)"],
                  ["Acciones", "Repaso guiado · ejercicios · miniquiz"],
                  ["Recompensa", "Mejora simulada de nota ÷ 10 menos costo de esfuerzo"],
                  ["Fin del episodio", "10 pasos o nota simulada ≥95"],
                  ["Entrenamiento", "700 episodios · α=.15 · γ=.90 · ε=1 · decaimiento=.992 · mínimo=.05"],
              ], [4.1 * cm, 13.1 * cm], font_size=8.1),
              para("Supuestos de respuesta del entorno", "h2"),
              para("La mejora esperada se calcula como fracción de la distancia a 100. Para notas bajas, medias y altas, los beneficios base de repaso son .120/.060/.030; ejercicios .075/.105/.060; miniquiz .040/.070/.115. Se multiplican por factores de asistencia (repaso: 1.00/.92/.82; ejercicios: .75/1.00/1.05; miniquiz: .60/.92/1.05). Los costos son .018, .015 y .012. Se agrega ruido normal con desviación 1.4 a la nota simulada."),
              Image(str(FIGURES / "sarsa_recompensa.png"), width=14.4 * cm, height=7.3 * cm),
              report_table(policy_rows, [4.3 * cm, 4.3 * cm, 4.3 * cm, 4.3 * cm], font_size=8.0),
              para(f"El retorno promedio en los primeros 50 episodios fue {RESULTS['return_first']:.2f}; en los últimos 50 fue {RESULTS['return_last']:.2f}. No se observa una mejora sostenida entre esas ventanas. El comportamiento y la política dependen de las transiciones y recompensas supuestas en el código, no de intervenciones medidas en alumnos.", "small"),
              PageBreak()]

    # 6. Conclusiones y referencias
    story += [para("07 · Conclusiones y siguientes pasos", "h1"),
              report_table([
                  ["Método", "Resultado", "Qué significa"],
                  ["Regresión", f"MAE {RESULTS['mae']:.2f} · R² {RESULTS['r2']:.3f}", "Capacidad predictiva insuficiente en la prueba."],
                  ["GMM", f"K={RESULTS['k']} · silhouette {RESULTS['silhouette']:.3f}", "Perfiles solapados; lectura solo descriptiva."],
                  ["SARSA", f"{RESULTS['return_first']:.2f} → {RESULTS['return_last']:.2f}", "Aprendizaje ilustrado dentro de un entorno simulado."],
              ], [3.0 * cm, 5.2 * cm, 9.0 * cm], font_size=8),
              para("Conclusiones", "h2"),
              para("• El dataset satisface el tamaño y variedad mínimos solicitados, aunque el publicador reconoce sesgo incorporado y columnas enmascaradas, lo que limita la generalización.<br/>• La regresión lineal no supera la referencia promedio; no conviene usarla para pronosticar el desempeño de una persona.<br/>• Los grupos GMM no tienen fronteras claras en esta representación.<br/>• SARSA enseña el ciclo estado–acción–recompensa en código, pero no prueba que un tutor real mejore las calificaciones.", "bullet", markup=True),
              para("Siguientes pasos", "h2"),
              para("Confirmar con el docente la reserva del dataset y la aceptación de esta fuente; revisar cómo se construyeron las notas; validar en otro periodo o institución; comparar regresión regularizada y modelos no lineales; evaluar errores por subgrupos con salvaguardas; y estudiar una intervención educativa con consentimiento, supervisión y medición controlada."),
              para("Referencias", "h2"),
              para("Bishop, C. M. (2006). <i>Pattern recognition and machine learning</i>. Springer.", "small", markup=True),
              para("Géron, A. (2022). <i>Hands-on machine learning with Scikit-Learn, Keras, and TensorFlow</i> (3.ª ed.). O’Reilly Media.", "small", markup=True),
              para("James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). <i>An introduction to statistical learning: With applications in R</i> (2.ª ed.). Springer.", "small", markup=True),
              para("Sutton, R. S., & Barto, A. G. (2018). <i>Reinforcement learning: An introduction</i> (2.ª ed.). MIT Press.", "small", markup=True),
              para("Elhemaly, M. (s. f.). <i>Students Grading Dataset</i> [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/mahmoudelhemaly/students-grading-dataset", "small", markup=True),
              para("Ramyfarouk81. (s. f.). <i>Student-Performance-Behavior</i> [Copia espejo]. GitHub. https://github.com/ramyfarouk81/Student-Performance-Behavior", "small", markup=True),
              para("Nota de procedencia: consulta data/raw/SOURCE.md y confirma con el docente la reserva del conjunto antes de la entrega final.", "small")]

    doc.build(story, onFirstPage=page_decor, onLaterPages=page_decor)


# -----------------------------------------------------------------------------
# Presentación apaisada de 16:9: una idea principal por diapositiva
# -----------------------------------------------------------------------------
SLIDE_W, SLIDE_H = 13.333 * inch, 7.5 * inch


def draw_round_rect(c, x, y, width, height, fill, radius=12, stroke=None):
    c.setFillColor(colors.HexColor(fill))
    c.setStrokeColor(colors.HexColor(stroke or fill))
    c.roundRect(x, y, width, height, radius, fill=1, stroke=bool(stroke))


def draw_para(c, text: str, x: float, top: float, width: float, size=16, color=INK, leading=None, bold=False):
    style = ParagraphStyle(
        f"slide_{size}_{bold}", fontName=BOLD_FONT if bold else BODY_FONT,
        fontSize=size, leading=leading or size * 1.35, textColor=colors.HexColor(color),
        alignment=TA_LEFT, spaceAfter=0,
    )
    p = Paragraph(text, style)
    _, height = p.wrap(width, SLIDE_H)
    p.drawOn(c, x, top - height)
    return height


def slide_base(c, number: int, title: str, kicker: str = "CASO 11 · RENDIMIENTO ACADÉMICO"):
    c.setFillColor(colors.HexColor(PAPER)); c.rect(0, 0, SLIDE_W, SLIDE_H, fill=1, stroke=0)
    c.setFillColor(colors.HexColor(NAVY)); c.rect(0, SLIDE_H - .15 * inch, SLIDE_W, .15 * inch, fill=1, stroke=0)
    c.setFillColor(colors.HexColor(TEAL)); c.setFont(BOLD_FONT, 8.5)
    c.drawString(.62 * inch, SLIDE_H - .55 * inch, kicker)
    draw_para(c, title, .62 * inch, SLIDE_H - .76 * inch, 11.9 * inch, size=25, color=NAVY, leading=29, bold=True)
    c.setFillColor(colors.HexColor(MUTED)); c.setFont(BODY_FONT, 8.5)
    c.drawString(.62 * inch, .35 * inch, "LI22 · Proyecto de Machine Learning · JIMENEZ CAMACHO RAUL")
    c.drawRightString(SLIDE_W - .62 * inch, .35 * inch, f"{number:02d} / 08")


def draw_metric(c, x, y, width, label, value, note, accent=BLUE):
    draw_round_rect(c, x, y, width, 1.15 * inch, WHITE, radius=11, stroke="#E0E6E9")
    c.setFillColor(colors.HexColor(accent)); c.roundRect(x, y, .07 * inch, 1.15 * inch, .03 * inch, fill=1, stroke=0)
    c.setFillColor(colors.HexColor(MUTED)); c.setFont(BOLD_FONT, 9)
    c.drawString(x + .22 * inch, y + .82 * inch, label.upper())
    c.setFillColor(colors.HexColor(NAVY)); c.setFont(BOLD_FONT, 23)
    c.drawString(x + .22 * inch, y + .39 * inch, value)
    c.setFillColor(colors.HexColor(MUTED)); c.setFont(BODY_FONT, 8)
    c.drawRightString(x + width - .18 * inch, y + .16 * inch, note)


def draw_bullet_block(c, bullets: list[str], x: float, top: float, width: float, size=15, gap=.19 * inch):
    y = top
    for bullet in bullets:
        c.setFillColor(colors.HexColor(TEAL)); c.circle(x + .045 * inch, y - .13 * inch, .045 * inch, fill=1, stroke=0)
        height = draw_para(c, bullet, x + .19 * inch, y, width - .19 * inch, size=size, leading=size * 1.37)
        y -= height + gap


def build_presentation() -> None:
    """Genera ocho diapositivas horizontales para exponer en clase."""
    path = DOCS / "presentacion.pdf"
    c = canvas.Canvas(str(path), pagesize=(SLIDE_W, SLIDE_H), pageCompression=1)
    c.setTitle("Rendimiento académico · LI22 · Escenario 11")
    c.setAuthor("JIMENEZ CAMACHO RAUL")

    # 1. Portada visual con una idea y una línea de lectura.
    c.setFillColor(colors.HexColor(NAVY)); c.rect(0, 0, SLIDE_W, SLIDE_H, fill=1, stroke=0)
    c.setFillColor(colors.HexColor(TEAL)); c.roundRect(.72 * inch, 6.43 * inch, 1.2 * inch, .09 * inch, .045 * inch, fill=1, stroke=0)
    draw_para(c, "LI22 · PROYECTO DE MACHINE LEARNING", .72 * inch, 6.12 * inch, 6.8 * inch, size=10, color="#B9D7D3", bold=True)
    draw_para(c, "Rendimiento<br/>académico", .72 * inch, 5.48 * inch, 6.5 * inch, size=36, color=WHITE, leading=42, bold=True)
    draw_para(c, "Estimar una nota · descubrir perfiles · aprender una política de apoyo", .74 * inch, 3.45 * inch, 6.2 * inch, size=15, color="#D7E1E5", leading=21)
    c.drawImage(str(FIGURES / "portada_concepto.png"), 7.0 * inch, 2.1 * inch, width=5.7 * inch, height=2.3 * inch, preserveAspectRatio=True, anchor="c", mask="auto")
    draw_round_rect(c, .72 * inch, 1.35 * inch, 5.65 * inch, .68 * inch, "#27445A", radius=10)
    c.setFillColor(colors.HexColor(WHITE)); c.setFont(BOLD_FONT, 11)
    c.drawString(.95 * inch, 1.75 * inch, "ESCENARIO 11  ·  JIMENEZ CAMACHO RAUL")
    c.setFillColor(colors.HexColor("#B9C8CF")); c.setFont(BODY_FONT, 9)
    c.drawString(.95 * inch, 1.49 * inch, "Universidad del Valle · 2026")
    c.setFillColor(colors.HexColor("#B9C8CF")); c.setFont(BODY_FONT, 8)
    c.drawRightString(SLIDE_W - .62 * inch, .4 * inch, "01 / 08")
    c.showPage()

    # 2. Dataset y calidad.
    slide_base(c, 2, "El conjunto cumple los mínimos; su origen limita el alcance")
    draw_metric(c, .62 * inch, 4.82 * inch, 2.35 * inch, "Registros", f"{RESULTS['rows']:,}", "CSV completo")
    draw_metric(c, 3.08 * inch, 4.82 * inch, 2.35 * inch, "Variables", str(RESULTS["columns"]), f"{RESULTS['numeric']} num. · {RESULTS['categorical']} cat.", TEAL)
    draw_metric(c, 5.54 * inch, 4.82 * inch, 2.35 * inch, "Duplicados", str(RESULTS["duplicates"]), "filas completas", GOLD)
    draw_round_rect(c, 8.18 * inch, 1.15 * inch, 4.53 * inch, 4.85 * inch, WHITE, radius=12, stroke="#E0E6E9")
    c.drawImage(str(FIGURES / "valores_faltantes.png"), 8.38 * inch, 3.0 * inch, width=4.1 * inch, height=2.5 * inch, preserveAspectRatio=True, anchor="c", mask="auto")
    draw_para(c, "El publicador afirma que son datos reales, pero reconoce sesgo añadido y columnas enmascaradas. No hay documentación independiente que confirme representatividad.", 8.45 * inch, 2.5 * inch, 3.95 * inch, size=11, color=INK, leading=15)
    draw_para(c, "Antes de entregar: confirmar con el docente la reserva y aceptación de la fuente.", .72 * inch, 3.95 * inch, 6.7 * inch, size=17, color=NAVY, leading=23, bold=True)
    draw_bullet_block(c, ["5.000 filas y 23 columnas", "12 variables numéricas · 11 categóricas", "Faltantes sobre todo en asistencia, tareas y educación parental"], .78 * inch, 3.13 * inch, 6.7 * inch, size=13)
    c.showPage()

    # 3. EDA.
    slide_base(c, 3, "Las relaciones lineales observadas con la nota son casi nulas")
    draw_round_rect(c, .62 * inch, 1.12 * inch, 6.05 * inch, 5.15 * inch, WHITE, radius=12, stroke="#E0E6E9")
    c.drawImage(str(FIGURES / "distribuciones.png"), .78 * inch, 3.68 * inch, width=5.7 * inch, height=2.32 * inch, preserveAspectRatio=True, anchor="c", mask="auto")
    c.drawImage(str(FIGURES / "correlaciones.png"), 1.38 * inch, 1.3 * inch, width=4.65 * inch, height=2.35 * inch, preserveAspectRatio=True, anchor="c", mask="auto")
    draw_para(c, "Correlación con Final_Score", 7.12 * inch, 5.53 * inch, 4.7 * inch, size=14, color=TEAL, bold=True)
    draw_bullet_block(c, [
        f"Nota parcial: r = {RESULTS['corr_midterm']:.3f}",
        f"Asistencia: r = {RESULTS['corr_attendance']:.3f}",
        f"Tareas: r = {RESULTS['corr_assignments']:.3f}",
        f"Horas de estudio: r = {RESULTS['corr_study']:.3f}",
    ], 7.12 * inch, 4.97 * inch, 5.0 * inch, size=15, gap=.15 * inch)
    draw_round_rect(c, 7.1 * inch, 1.4 * inch, 5.0 * inch, 1.05 * inch, "#E5F0EE", radius=10)
    draw_para(c, "Esto explica por qué la regresión lineal logra poco poder predictivo en esta muestra.", 7.4 * inch, 2.15 * inch, 4.4 * inch, size=13, color=NAVY, leading=18, bold=True)
    c.showPage()

    # 4. Preparación.
    slide_base(c, 4, "Preparamos las variables sin dejar que la prueba filtre al modelo")
    steps = [
        ("01", "Excluir", "ID, nombre, correo, Total_Score y Grade", BLUE),
        ("02", "Separar", "80% entrenamiento · 20% prueba", TEAL),
        ("03", "Transformar", "Mediana y escala para numéricas; moda y one-hot para categorías", GOLD),
        ("04", "Ajustar", "Pipeline de scikit-learn con semilla 42", BLUE),
    ]
    x_positions = [.72, 3.9, 7.08, 10.26]
    for x, (number, title, detail, color) in zip(x_positions, steps):
        draw_round_rect(c, x * inch, 2.45 * inch, 2.35 * inch, 2.55 * inch, WHITE, radius=13, stroke="#E0E6E9")
        c.setFillColor(colors.HexColor(color)); c.circle((x + .36) * inch, 4.57 * inch, .22 * inch, fill=1, stroke=0)
        c.setFillColor(colors.white if color != GOLD else colors.HexColor(NAVY)); c.setFont(BOLD_FONT, 9)
        c.drawCentredString((x + .36) * inch, 4.54 * inch, number)
        draw_para(c, title, (x + .22) * inch, 4.05 * inch, 1.95 * inch, size=17, color=NAVY, bold=True)
        draw_para(c, detail, (x + .22) * inch, 3.45 * inch, 1.95 * inch, size=11, color=INK, leading=15)
    for x in [3.37, 6.55, 9.73]:
        c.setFillColor(colors.HexColor(MUTED)); c.setFont(BOLD_FONT, 16); c.drawCentredString(x * inch, 3.55 * inch, "→")
    draw_round_rect(c, .72 * inch, 1.25 * inch, 11.9 * inch, .78 * inch, "#E5F0EE", radius=10)
    draw_para(c, "La imputación, el escalado y la codificación se ajustan dentro del pipeline usando solo el conjunto de entrenamiento.", .98 * inch, 1.82 * inch, 11.4 * inch, size=12, color=NAVY, leading=16, bold=True)
    c.showPage()

    # 5. Regresión.
    slide_base(c, 5, "La regresión no supera la referencia de predecir el promedio")
    draw_metric(c, .72 * inch, 4.75 * inch, 2.25 * inch, "MAE", f"{RESULTS['mae']:.2f}", "puntos promedio")
    draw_metric(c, 3.1 * inch, 4.75 * inch, 2.25 * inch, "RMSE", f"{RESULTS['rmse']:.2f}", "puntos", TEAL)
    draw_metric(c, 5.48 * inch, 4.75 * inch, 2.25 * inch, "R²", f"{RESULTS['r2']:.3f}", "negativo", GOLD)
    draw_round_rect(c, 8.02 * inch, 1.16 * inch, 4.65 * inch, 5.05 * inch, WHITE, radius=12, stroke="#E0E6E9")
    c.drawImage(str(FIGURES / "regresion_prueba.png"), 8.25 * inch, 2.2 * inch, width=4.18 * inch, height=3.45 * inch, preserveAspectRatio=True, anchor="c", mask="auto")
    draw_para(c, "Cada punto representa una observación de prueba; la diagonal sería una estimación perfecta.", 8.35 * inch, 2.03 * inch, 4.0 * inch, size=10, color=MUTED)
    draw_para(c, "¿Qué significa?", .82 * inch, 3.92 * inch, 6.4 * inch, size=18, color=TEAL, bold=True)
    draw_bullet_block(c, ["El error absoluto típico ronda los 15 puntos.", "R² < 0: esta reserva se predice peor que con el promedio de entrenamiento.", "La precisión no alcanza para pronósticos individuales."], .82 * inch, 3.35 * inch, 6.65 * inch, size=13, gap=.18 * inch)
    c.showPage()

    # 6. GMM.
    slide_base(c, 6, "GMM elige seis componentes, pero los perfiles se solapan")
    draw_metric(c, .72 * inch, 4.85 * inch, 2.4 * inch, "Componentes", str(RESULTS["k"]), "mínimo BIC")
    draw_metric(c, 3.25 * inch, 4.85 * inch, 2.4 * inch, "Silhouette", f"{RESULTS['silhouette']:.3f}", "separación débil", GOLD)
    draw_round_rect(c, 6.25 * inch, 1.17 * inch, 6.4 * inch, 5.08 * inch, WHITE, radius=12, stroke="#E0E6E9")
    c.drawImage(str(FIGURES / "gmm_bic.png"), 6.48 * inch, 3.5 * inch, width=5.95 * inch, height=2.3 * inch, preserveAspectRatio=True, anchor="c", mask="auto")
    c.drawImage(str(FIGURES / "gmm_perfiles.png"), 7.45 * inch, 1.34 * inch, width=4.1 * inch, height=2.05 * inch, preserveAspectRatio=True, anchor="c", mask="auto")
    draw_para(c, "Final_Score y Grade no entran al agrupamiento. Se comparó K=2…10; BIC menor favorece el modelo seleccionado.", .78 * inch, 4.1 * inch, 5.0 * inch, size=14, color=NAVY, leading=20, bold=True)
    draw_para(c, "La silhouette cercana a cero muestra que los grupos no están claramente separados. Sirven como resumen exploratorio de esta muestra.", .78 * inch, 2.85 * inch, 5.0 * inch, size=13, color=INK, leading=18)
    c.showPage()

    # 7. SARSA.
    slide_base(c, 7, "SARSA aprende dentro de un tutor; la mejora no es evidencia real")
    draw_round_rect(c, .62 * inch, 3.5 * inch, 5.15 * inch, 2.55 * inch, WHITE, radius=12, stroke="#E0E6E9")
    c.drawImage(str(FIGURES / "sarsa_recompensa.png"), .82 * inch, 3.68 * inch, width=4.75 * inch, height=2.2 * inch, preserveAspectRatio=True, anchor="c", mask="auto")
    draw_round_rect(c, 5.98 * inch, 3.5 * inch, 6.68 * inch, 2.55 * inch, WHITE, radius=12, stroke="#E0E6E9")
    c.drawImage(str(FIGURES / "sarsa_politica.png"), 6.28 * inch, 3.69 * inch, width=6.08 * inch, height=2.15 * inch, preserveAspectRatio=True, anchor="c", mask="auto")
    draw_metric(c, .72 * inch, 1.5 * inch, 2.7 * inch, "Estado", "3 × 3", "nota × asistencia", BLUE)
    draw_metric(c, 3.55 * inch, 1.5 * inch, 2.7 * inch, "Acciones", "3", "repaso · práctica · quiz", TEAL)
    draw_metric(c, 6.38 * inch, 1.5 * inch, 2.7 * inch, "Episodios", "700", "α=.15 · γ=.90", GOLD)
    draw_round_rect(c, 9.2 * inch, 1.5 * inch, 3.45 * inch, 1.15 * inch, "#F5EBD6", radius=10)
    draw_para(c, f"Retorno primeros / últimos 50: {RESULTS['return_first']:.2f} / {RESULTS['return_last']:.2f}", 9.42 * inch, 2.39 * inch, 3.0 * inch, size=11, color=NAVY, leading=15, bold=True)
    draw_para(c, "La respuesta de cada actividad y su costo son supuestos didácticos escritos en el código; la curva refleja esos supuestos.", .76 * inch, 1.08 * inch, 11.9 * inch, size=11, color=MUTED, leading=15)
    c.showPage()

    # 8. Síntesis.
    slide_base(c, 8, "Una demostración reproducible, todavía lejos de un uso real")
    cards = [
        ("REGRESIÓN", "R² negativo", "No estima la nota con precisión suficiente.", BLUE),
        ("GMM", "Solapamiento", "Perfiles descriptivos, sin fronteras claras.", TEAL),
        ("SARSA", "Simulación", "Demuestra el método, no una intervención real.", GOLD),
    ]
    for idx, (title, bold, note, accent) in enumerate(cards):
        x = (.72 + idx * 4.05) * inch
        draw_round_rect(c, x, 3.78 * inch, 3.72 * inch, 1.72 * inch, WHITE, radius=13, stroke="#E0E6E9")
        c.setFillColor(colors.HexColor(accent)); c.roundRect(x, 3.78 * inch, .075 * inch, 1.72 * inch, .03 * inch, fill=1, stroke=0)
        draw_para(c, title, x + .27 * inch, 5.15 * inch, 3.15 * inch, size=9, color=TEAL, bold=True)
        draw_para(c, bold, x + .27 * inch, 4.78 * inch, 3.15 * inch, size=19, color=NAVY, bold=True)
        draw_para(c, note, x + .27 * inch, 4.25 * inch, 3.15 * inch, size=11.5, color=INK, leading=15)
    draw_para(c, "Para avanzar", .75 * inch, 3.22 * inch, 3.0 * inch, size=15, color=TEAL, bold=True)
    draw_bullet_block(c, [
        "Validar la fuente y repetir el análisis en otro periodo o institución.",
        "Probar modelos adicionales y revisar errores por grupos.",
        "Cualquier apoyo debe evaluarse con docentes, consentimiento y supervisión humana.",
    ], .82 * inch, 2.72 * inch, 11.8 * inch, size=12.5, gap=.1 * inch)
    draw_para(c, "Fuentes de método: James et al. (2021) · Bishop (2006) · Sutton & Barto (2018). Datos: Elhemaly, Students Grading Dataset (Kaggle).", .75 * inch, .82 * inch, 11.8 * inch, size=8.8, color=MUTED, leading=12)
    c.showPage()
    c.save()


def main() -> None:
    make_figures()
    build_report()
    build_presentation()
    print(f"Filas analizadas: {RESULTS['rows']:,}")
    print(f"Regresión: MAE={RESULTS['mae']:.3f}; RMSE={RESULTS['rmse']:.3f}; R2={RESULTS['r2']:.3f}")
    print(f"GMM: K={RESULTS['k']}; BIC={RESULTS['bic']:.1f}; silhouette={RESULTS['silhouette']:.3f}")
    print(f"SARSA: retorno inicial={RESULTS['return_first']:.3f}; final={RESULTS['return_last']:.3f}")
    print(f"Informe y presentación guardados en {DOCS}")


if __name__ == "__main__":
    main()
