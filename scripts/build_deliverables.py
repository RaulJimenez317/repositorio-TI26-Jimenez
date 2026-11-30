"""Build the Spanish final report and presentation PDF using repository data."""

from __future__ import annotations

import sys
from pathlib import Path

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
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, PageBreak, PageTemplate, Paragraph,
    Spacer, Table, TableStyle,
)

from src.project import (
    CLUSTER_FEATURES, ROOT as PROJECT_ROOT, load_data, prepare_gmm,
    prepare_regression, train_sarsa,
)

OUT = ROOT / "docs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAVY = colors.HexColor("#16324F")
BLUE = colors.HexColor("#2878B5")
TEAL = colors.HexColor("#2A9D8F")
PALE = colors.HexColor("#EAF2F8")
INK = colors.HexColor("#243447")
GRAY = colors.HexColor("#65758B")

# Use local Windows Arial for full Spanish glyph coverage.
FONT = Path("C:/Windows/Fonts/arial.ttf")
FONT_BOLD = Path("C:/Windows/Fonts/arialbd.ttf")
if FONT.exists() and FONT_BOLD.exists():
    pdfmetrics.registerFont(TTFont("ProjectArial", str(FONT)))
    pdfmetrics.registerFont(TTFont("ProjectArial-Bold", str(FONT_BOLD)))
    BODY_FONT, BOLD_FONT = "ProjectArial", "ProjectArial-Bold"
else:
    BODY_FONT, BOLD_FONT = "Helvetica", "Helvetica-Bold"

sns.set_theme(style="whitegrid", palette="deep")
df = load_data()
reg_model, X_train, X_test, y_train, y_test, y_pred, reg_metrics = prepare_regression(df)
prep, X_scaled, gmm_scores, gmm, cluster_labels = prepare_gmm(df)
q, returns, env = train_sarsa(df, episodes=700, seed=42)
selected_gmm = gmm_scores.loc[gmm_scores.components == gmm.n_components].iloc[0]


def make_figures():
    # Missing-value summary.
    missing = df.isna().sum().loc[lambda x: x > 0].sort_values()
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    missing.plot.barh(ax=ax, color="#2878b5")
    ax.set(xlabel="Registros faltantes", ylabel="", title="Valores faltantes en la fuente")
    fig.tight_layout()
    fig.savefig(FIG / "missing_values.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # EDA evidence: distributions and correlations shown together in report/deck.
    eda_cols = ["Attendance (%)", "Midterm_Score", "Final_Score", "Assignments_Avg", "Study_Hours_per_Week"]
    plot_data = df[eda_cols].rename(columns={
        "Attendance (%)": "Asistencia", "Midterm_Score": "Parcial",
        "Final_Score": "Final", "Assignments_Avg": "Tareas",
        "Study_Hours_per_Week": "Horas de estudio",
    })
    fig, axes = plt.subplots(3, 2, figsize=(6.0, 4.8))
    for col, ax in zip(plot_data.columns, axes.flat):
        sns.histplot(plot_data[col], bins=18, ax=ax, color="#2878b5")
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("")
    axes.flat[-1].axis("off")
    fig.tight_layout()
    hist_path = FIG / "eda_histograms_tmp.png"
    fig.savefig(hist_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    hist = plt.imread(hist_path)
    corr_cols = ["Attendance (%)", "Midterm_Score", "Final_Score", "Assignments_Avg", "Quizzes_Avg", "Study_Hours_per_Week", "Sleep_Hours_per_Night"]
    corr = df[corr_cols].corr().rename(index={
        "Attendance (%)": "Asist.", "Midterm_Score": "Parcial", "Final_Score": "Final",
        "Assignments_Avg": "Tareas", "Quizzes_Avg": "Quizzes", "Study_Hours_per_Week": "Estudio",
        "Sleep_Hours_per_Night": "Sueño",
    }, columns={
        "Attendance (%)": "Asist.", "Midterm_Score": "Parcial", "Final_Score": "Final",
        "Assignments_Avg": "Tareas", "Quizzes_Avg": "Quizzes", "Study_Hours_per_Week": "Estudio",
        "Sleep_Hours_per_Night": "Sueño",
    })
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, square=True, ax=ax,
                cbar_kws={"shrink": .72}, annot=True, fmt=".2f", annot_kws={"size": 7})
    ax.set_title("Correlaciones de Pearson", fontsize=10)
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", rotation=0, labelsize=7)
    fig.tight_layout()
    corr_path = FIG / "eda_correlations_tmp.png"
    fig.savefig(corr_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    corr_img = plt.imread(corr_path)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.axis("off")
    ax.imshow(hist, extent=(0, .55, 0, 1), aspect="auto")
    ax.imshow(corr_img, extent=(.55, 1, 0, 1), aspect="auto")
    fig.savefig(FIG / "eda_overview.png", dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    hist_path.unlink(missing_ok=True)
    corr_path.unlink(missing_ok=True)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(y_test, y_pred, alpha=.30, s=15, color="#2878b5")
    lo, hi = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color="#d1495b", lw=1.5)
    ax.set(xlabel="Nota observada", ylabel="Nota estimada", title="Regresión lineal en prueba")
    fig.tight_layout()
    fig.savefig(FIG / "regression_holdout.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    profiles = df[CLUSTER_FEATURES].copy()
    profiles["Perfil"] = cluster_labels
    medians = profiles.groupby("Perfil").median()
    cols = ["Attendance (%)", "Midterm_Score", "Assignments_Avg", "Study_Hours_per_Week"]
    plot = medians[cols].copy()
    plot.columns = ["Asistencia", "Parcial", "Tareas", "Horas estudio"]
    fig, ax = plt.subplots(figsize=(7.1, 3.5))
    plot.T.plot(ax=ax, marker="o", linewidth=2)
    ax.set(title="Medianas de los perfiles GMM", ylabel="Valor mediano", xlabel="Indicador")
    ax.legend(title="Componente")
    fig.tight_layout()
    fig.savefig(FIG / "gmm_profiles.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.1, 3.4))
    ax.plot(returns, alpha=.22, color="#8b9bb4", lw=.7)
    ax.plot(returns.rolling(30, min_periods=1).mean(), color="#145da0", lw=2)
    ax.set(title="SARSA: retorno por episodio", xlabel="Episodio", ylabel="Recompensa acumulada")
    fig.tight_layout()
    fig.savefig(FIG / "sarsa_rewards.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def stats():
    return {
        "rows": len(df), "columns": len(df.columns),
        "numeric": len(df.select_dtypes(include="number").columns),
        "categorical": len(df.select_dtypes(exclude="number").columns),
        "duplicates": int(df.duplicated().sum()),
        "null_attendance": int(df["Attendance (%)"].isna().sum()),
        "null_assignments": int(df["Assignments_Avg"].isna().sum()),
        "null_parent": int(df["Parent_Education_Level"].isna().sum()),
        "mae": reg_metrics["MAE"], "rmse": reg_metrics["RMSE"], "r2": reg_metrics["R2"],
        "k": gmm.n_components, "bic": float(selected_gmm["BIC"]),
        "silhouette": float(selected_gmm["silhouette"]),
        "cluster_counts": pd.Series(cluster_labels).value_counts().sort_index().tolist(),
        "cluster_sizes_text": ", ".join(f"{int(n):,}" for n in pd.Series(cluster_labels).value_counts().sort_index()),
        "study_hours_min": float(df.assign(cluster=cluster_labels).groupby("cluster")["Study_Hours_per_Week"].median().min()),
        "study_hours_max": float(df.assign(cluster=cluster_labels).groupby("cluster")["Study_Hours_per_Week"].median().max()),
        "return_first": float(returns.iloc[:50].mean()),
        "return_last": float(returns.iloc[-50:].mean()),
        "return_min": float(returns.min()), "return_max": float(returns.max()),
    }


S = stats()
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="CoverTitle", fontName=BOLD_FONT, fontSize=27, leading=33,
                          textColor=NAVY, alignment=TA_CENTER, spaceAfter=15))
styles.add(ParagraphStyle(name="CoverMeta", fontName=BODY_FONT, fontSize=13, leading=20,
                          textColor=GRAY, alignment=TA_CENTER))
styles.add(ParagraphStyle(name="H1x", fontName=BOLD_FONT, fontSize=17, leading=22,
                          textColor=NAVY, spaceBefore=13, spaceAfter=8, keepWithNext=True))
styles.add(ParagraphStyle(name="H2x", fontName=BOLD_FONT, fontSize=12.5, leading=16,
                          textColor=BLUE, spaceBefore=9, spaceAfter=5, keepWithNext=True))
styles.add(ParagraphStyle(name="Bodyx", fontName=BODY_FONT, fontSize=9.2, leading=13.5,
                          textColor=INK, spaceAfter=6, alignment=TA_LEFT))
styles.add(ParagraphStyle(name="Smallx", fontName=BODY_FONT, fontSize=8, leading=10.5,
                          textColor=GRAY, spaceAfter=4))
styles.add(ParagraphStyle(name="Bulletx", fontName=BODY_FONT, fontSize=9.1, leading=13,
                          leftIndent=13, firstLineIndent=-8, textColor=INK, spaceAfter=4))


def P(text, style="Bodyx"):
    return Paragraph(text, styles[style])


def header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        w, h = A4
        canvas.setStrokeColor(colors.HexColor("#D6E0EA"))
        canvas.line(1.7*cm, h-1.35*cm, w-1.7*cm, h-1.35*cm)
        canvas.setFont(BODY_FONT, 8)
        canvas.setFillColor(GRAY)
        canvas.drawString(1.7*cm, h-1.1*cm, "LI22 | Predicción de rendimiento académico | Caso 11")
        canvas.drawRightString(w-1.7*cm, .95*cm, f"{doc.page}")
    canvas.restoreState()


def make_report():
    doc = BaseDocTemplate(str(OUT / "Informe_final.pdf"), pagesize=A4,
                          leftMargin=1.8*cm, rightMargin=1.8*cm,
                          topMargin=1.8*cm, bottomMargin=1.55*cm,
                          title="Predicción de rendimiento académico - LI22 caso 11",
                          author="Raúl Jiménez Camacho")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="all", frames=frame, onPage=header_footer)])
    story = []

    def styled_table(rows, widths, font_size=7.5):
        table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), BOLD_FONT),
            ("FONTNAME", (0, 1), (-1, -1), BODY_FONT),
            ("FONTSIZE", (0, 0), (-1, -1), font_size),
            ("LEADING", (0, 0), (-1, -1), font_size + 2),
            ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#D9D9D9")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return table
    story += [Spacer(1, 3.1*cm), P("UNIVERSIDAD DEL VALLE", "CoverMeta"), Spacer(1, 1.2*cm),
              P("Predicción de rendimiento académico", "CoverTitle"),
              P("Regresión lineal, perfiles GMM y tutor simulado con SARSA", "CoverMeta"),
              Spacer(1, 2.1*cm), P("Proyecto de Machine Learning | LI22", "CoverMeta"),
              P("Escenario 11", "CoverMeta"), P("JIMENEZ CAMACHO RAUL", "CoverMeta"),
              P("Dataset: Students Grading Dataset, 5.000 registros", "CoverMeta"),
              P("30 de noviembre de 2026", "CoverMeta"), PageBreak()]

    story += [P("Resumen ejecutivo", "H1x"),
              P("Este proyecto analiza el rendimiento académico mediante tres enfoques complementarios. La regresión lineal estima la calificación final desde variables académicas y de contexto. Gaussian Mixture Models (GMM) explora perfiles sin usar Final_Score ni Grade como guía. SARSA aprende una política dentro de un tutor simulado. La regresión obtuvo MAE de %.2f puntos, RMSE de %.2f y R² de %.3f, por lo que no superó la referencia constante de la media. GMM eligió %s componentes por BIC, aunque su silhouette de %.3f muestra una separación débil. La recompensa media simulada fue %.2f en los primeros 50 episodios y %.2f en los últimos 50, sin mejora sostenida entre esas ventanas. Estos resultados apoyan una discusión exploratoria, no decisiones automáticas sobre estudiantes." % (S["mae"], S["rmse"], S["r2"], S["k"], S["silhouette"], S["return_first"], S["return_last"])),
              P("1. Problema, contexto y objetivos", "H1x"),
              P("El escenario asignado propone predecir rendimiento académico y explorar estrategias de refuerzo educativo. Una estimación temprana podría ayudar a orientar recursos de apoyo, pero los datos disponibles y la evaluación actual no justifican decisiones individuales automatizadas. El objetivo técnico es estimar la nota final con una regresión lineal, identificar perfiles académicos con GMM y demostrar SARSA en una simulación transparente."),
              P("2. Dataset y fuente", "H1x"),
              P("Se utilizó Students Grading Dataset, difundido en Kaggle por Mahmoud Elhemaly y consultado mediante una copia espejo de GitHub. El archivo contiene %s filas y %s variables: %s numéricas y %s categóricas. Incluye resultados de parciales, nota final, promedio de tareas y quizzes, proyectos, participación, asistencia, hábitos de estudio, sueño, estrés y características demográficas. El origen se describe como registros anonimizados de un proveedor educativo privado. El CSV reducido ya existente en el repositorio se conservó y no se usó para el análisis principal." % (f"{S['rows']:,}", S["columns"], S["numeric"], S["categorical"])),
              P("Variables utilizadas en los modelos", "H2x"),
              styled_table([
                  ["Variable", "Tipo", "Descripción"],
                  ["Final_Score", "Objetivo", "Calificación final del curso, escala 0 a 100."],
                  ["Age", "Numérica", "Edad en años."],
                  ["Attendance (%)", "Numérica", "Porcentaje de asistencia."],
                  ["Midterm_Score", "Numérica", "Calificación del examen parcial, escala 0 a 100."],
                  ["Assignments_Avg", "Numérica", "Promedio de calificaciones de tareas, escala 0 a 100."],
                  ["Quizzes_Avg", "Numérica", "Promedio de quizzes, escala 0 a 100."],
                  ["Participation_Score", "Numérica", "Puntaje de participación, escala 0 a 10."],
                  ["Projects_Score", "Numérica", "Calificación de proyectos, escala 0 a 100."],
                  ["Study_Hours_per_Week", "Numérica", "Horas de estudio por semana."],
                  ["Stress_Level (1-10)", "Numérica", "Nivel de estrés reportado, escala 1 a 10."],
                  ["Sleep_Hours_per_Night", "Numérica", "Horas de sueño por noche."],
                  ["Gender", "Categórica", "Categoría de género registrada en la fuente."],
                  ["Department", "Categórica", "Departamento o área académica."],
                  ["Extracurricular_Activities", "Categórica", "Participación en actividades extracurriculares (sí/no)."],
                  ["Internet_Access_at_Home", "Categórica", "Acceso a internet en el hogar (sí/no)."],
                  ["Parent_Education_Level", "Categórica", "Nivel educativo más alto de los padres o tutores."],
                  ["Family_Income_Level", "Categórica", "Nivel de ingreso familiar por categoría."],
              ], [4.0*cm, 2.1*cm, 11.3*cm], font_size=7.1),
              P("La fuente tiene faltantes en asistencia (%s; %.1f%%), promedio de tareas (%s; %.1f%%) y educación parental (%s; %.1f%%). No se observaron filas duplicadas. El origen también declara que algunos datos contienen sesgos añadidos y ciertas columnas han sido anonimizadas. Por ello, la muestra no se presenta como representativa de la Universidad del Valle ni de una población general. La licencia y condiciones de redistribución deben confirmarse en Kaggle antes de publicar el conjunto." % (S["null_attendance"], 100*S["null_attendance"]/S["rows"], S["null_assignments"], 100*S["null_assignments"]/S["rows"], S["null_parent"], 100*S["null_parent"]/S["rows"])),
              Image(str(FIG / "missing_values.png"), width=15.3*cm, height=7.1*cm),
              P("Figura 1. Variables con valores faltantes en el CSV de origen.", "Smallx"),
              P("3. Análisis exploratorio", "H1x"),
              P("El análisis incluye tipos de datos, estadísticas descriptivas, distribuciones, correlaciones numéricas y comparación descriptiva de notas por departamento. La distribución de notas finales y demás indicadores ayuda a caracterizar variabilidad; la asociación entre el parcial y la nota final no se asume causal. Las puntuaciones están en escala 0–100, mientras participación y estrés usan escalas más cortas."),
              styled_table([
                  ["Indicador", "Media", "Mediana", "Desv. estándar"],
                  *[[label, f"{df[col].mean():.2f}", f"{df[col].median():.2f}", f"{df[col].std():.2f}"]
                    for col, label in [("Attendance (%)", "Asistencia (%)"), ("Midterm_Score", "Nota parcial"),
                                       ("Final_Score", "Nota final"), ("Assignments_Avg", "Promedio tareas"),
                                       ("Study_Hours_per_Week", "Horas estudio/semana")]],
              ], [5.0*cm, 3.5*cm, 3.5*cm, 5.4*cm], font_size=7.5),
              Spacer(1, 6),
              Image(str(FIG / "eda_overview.png"), width=16.8*cm, height=6.7*cm),
              P("Figura 2. Distribuciones de variables y correlaciones de Pearson. Final_Score presenta correlación cercana a cero con asistencia (-0.025), parcial (0.001), tareas (0.011) y horas de estudio (0.009) en esta fuente.", "Smallx"),
              P("4. Preprocesamiento", "H1x"),
              P("Se excluyeron Student_ID, nombres y correo por ser identificadores personales. Para predecir Final_Score se excluyeron también Total_Score y Grade, que contienen información derivada del desempeño final. La regresión usa diez predictores numéricos y seis categóricos. Los faltantes numéricos se imputan con mediana, las categorías con la moda, las variables numéricas se estandarizan y las categóricas se codifican con one-hot. Las transformaciones se ajustan en pipelines después de la partición 80/20, con semilla 42. El cuaderno 02 genera `data/processed/students_model_ready.csv` para inspección reproducible."),
              P("5. Fundamentos matemáticos", "H1x"),
              P("Regresión lineal. El modelo estima ŷ = β₀ + Σⱼ βⱼxⱼ y ajusta sus parámetros para minimizar Σᵢ(yᵢ − ŷᵢ)² en entrenamiento. MAE resume el error absoluto, RMSE da más peso a errores grandes y R² compara con la media del conjunto de entrenamiento."),
              P("Gaussian Mixture Model. La densidad se expresa p(x) = Σₖ πₖ N(x | μₖ, Σₖ), donde πₖ son pesos de mezcla, μₖ medias y Σₖ matrices de covarianza. El ajuste por EM alterna responsabilidades de pertenencia y actualización de parámetros. El BIC penaliza complejidad (menor es preferible); silhouette resume separación y cohesión geométrica."),
              P("SARSA. La actualización on-policy es Q(s,a) ← Q(s,a) + α[r + γQ(s′,a′) − Q(s,a)]. La acción a′ se elige según la política que se está ejecutando. La exploración ε-greedy permite probar acciones al inicio y se reduce gradualmente."),
              P("6. Implementación y evaluación supervisada", "H1x"),
              P("Se entrenó LinearRegression con 4.000 observaciones y se evaluó en una reserva de 1.000 observaciones. El modelo no agrega regularización, y se usa el ajuste por mínimos cuadrados de scikit-learn. Los resultados fueron MAE = %.3f, RMSE = %.3f y R² = %.3f. El R² negativo indica que, en esta partición, la regresión generaliza ligeramente peor que predecir siempre el promedio de entrenamiento. El error medio de casi 15 puntos limita su utilidad para estimaciones individuales. La figura muestra dispersión amplia y poca alineación con la diagonal." % (S["mae"], S["rmse"], S["r2"])),
              Image(str(FIG / "regression_holdout.png"), width=12.4*cm, height=10.7*cm),
              P("Figura 3. Predicción frente a nota observada en el conjunto de prueba.", "Smallx"),
              P("La evaluación usa una partición aleatoria y no representa una predicción temporal. Las asociaciones de los coeficientes no deben interpretarse como efectos de asistencia, sueño u otras variables. Conviene medir una referencia y probar validación cruzada, evaluación temporal y variables mejor documentadas antes de proponer uso práctico."),
              P("7. Aprendizaje no supervisado", "H1x"),
              P("Se ajustó GMM a nueve indicadores de desempeño y hábitos, imputados por mediana y estandarizados. Se excluyeron Final_Score y Grade, que no se usaron como guía del modelo no supervisado. Se compararon de dos a diez componentes mediante BIC y silhouette; el BIC mínimo correspondió a %s componentes (%s). La silhouette fue %.3f, lo que indica que los grupos se solapan y su separación es débil. Los tamaños de los componentes, en orden de etiqueta, son: %s estudiantes." % (S["k"], f"{S['bic']:.1f}", S["silhouette"], S["cluster_sizes_text"]) ),
              P("Parámetros de GMM: covarianza completa, semilla 42, regularización de covarianza 1e-5; tres inicializaciones para comparar componentes y cinco para el modelo seleccionado. El silhouette se calcula sobre una muestra aleatoria de hasta 2.000 registros."),
              Image(str(FIG / "gmm_profiles.png"), width=15.2*cm, height=7.5*cm),
              P("Figura 4. Medianas de cuatro variables en cada componente. Los números de componente son etiquetas arbitrarias.", "Smallx"),
              P("Las medianas de horas de estudio abarcan de %.1f a %.1f por semana entre componentes. Las demás variables ayudan a describir cada perfil, aunque la silhouette baja indica amplio solapamiento. Esto debe leerse como perfil descriptivo de la muestra, no como clases naturales confirmadas. El número de componentes depende de la especificación gaussiana, la escala y la selección del modelo." % (S["study_hours_min"], S["study_hours_max"])),
              P("8. Aprendizaje por refuerzo: entorno SARSA", "H1x"),
              P("El entorno crea episodios de hasta diez acciones. El estado combina tres bandas de nota parcial (<60, 60–74, ≥75) y tres de asistencia (<60%, 60–79%, ≥80%). El agente elige repaso guiado, ejercicios o miniquiz. La respuesta esperada a cada acción depende de la banda de nota y asistencia; repaso, ejercicios y miniquiz tienen beneficios y costos supuestos. La mejora disminuye cerca de 100 y recibe ruido aleatorio. La recompensa es la mejora simulada en décimas menos el costo. El episodio termina al completar diez acciones o al alcanzar una nota simulada de 95."),
              P("Beneficio esperado como fracción de la nota restante, antes del ajuste por asistencia", "H2x"),
              styled_table([
                  ["Banda de nota", "Repaso guiado", "Ejercicios", "Miniquiz"],
                  ["Baja (<60)", "0.120", "0.075", "0.040"],
                  ["Media (60-74)", "0.060", "0.105", "0.070"],
                  ["Alta (≥75)", "0.030", "0.060", "0.115"],
              ], [4.5*cm, 4.5*cm, 4.2*cm, 4.2*cm], font_size=7.5),
              P("El ajuste adicional por asistencia (baja, media, alta) es: repaso [1.00, 0.92, 0.82], ejercicios [0.75, 1.00, 1.05] y miniquiz [0.60, 0.92, 1.05]. Los costos de esfuerzo son 0.018, 0.015 y 0.012 respectivamente. Son supuestos explícitos para que la mejor acción pueda variar según el estado; no se estimaron con datos de estudiantes."),
              P("Se entrenó durante 700 episodios con α=0.15, γ=0.90, ε inicial=1, decaimiento 0.992 y ε mínimo 0.05. La recompensa promedio fue %.3f en los primeros 50 episodios y %.3f en los últimos 50. El retorno por episodio fluctúa. El comportamiento muestra aprendizaje bajo los supuestos implementados, no eficacia real del tutor." % (S["return_first"], S["return_last"])),
              Image(str(FIG / "sarsa_rewards.png"), width=15.2*cm, height=7.3*cm),
              P("Figura 5. Recompensa simulada por episodio y media móvil de 30 episodios.", "Smallx"),
              P("Las transiciones y recompensas son supuestos ilustrativos, no estimaciones causales derivadas de datos longitudinales. Para evaluar un tutor real se necesitarían asignaciones de intervención, medidas antes y después, controles de seguridad y supervisión docente."),
              P("9. Comparación, conclusiones y mejoras", "H1x"),
              P("La regresión estima una variable continua, pero su capacidad predictiva fue baja en la reserva utilizada. GMM encontró dos componentes por BIC, con poca separación geométrica. SARSA aprendió en una dinámica artificial, cuyo retorno depende directamente de las recompensas elegidas. Estas métricas describen objetivos diferentes y no se comparan entre sí."),
              P("Conclusiones principales", "H2x"),
              P("• El dataset cumple los mínimos de tamaño, número de variables, tipos y necesidad de preprocesamiento, pero sus limitaciones de origen reducen la generalización.\n• La regresión lineal no aporta precisión suficiente para estimar calificaciones individuales con confianza.<br/>• Los perfiles GMM son exploratorios: la silhouette baja impide afirmar que existan grupos claramente separados.<br/>• SARSA demuestra interacción estado-acción-recompensa y actualización on-policy, pero no evalúa una intervención educativa real."),
              P("Mejoras sugeridas: validar resultados en otro periodo o institución, documentar el cálculo de calificaciones, comparar regresión regularizada y árboles, medir desempeño por grupos con consentimiento y criterios éticos, estudiar robustez de GMM y diseñar una evaluación controlada antes de usar tutoría adaptativa."),
              P("10. Referencias", "H1x"),
              P("James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). <i>An introduction to statistical learning: With applications in R</i> (2nd ed.). Springer."),
              P("Bishop, C. M. (2006). <i>Pattern recognition and machine learning</i>. Springer."),
              P("Sutton, R. S., & Barto, A. G. (2018). <i>Reinforcement learning: An introduction</i> (2nd ed.). MIT Press."),
              P("Géron, A. (2022). <i>Hands-on machine learning with Scikit-Learn, Keras, and TensorFlow</i> (3rd ed.). O’Reilly Media."),
              P("Elhemaly, M. (s. f.). <i>Students Grading Dataset</i> [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/mahmoudelhemaly/students-grading-dataset", "Smallx"),
              P("Ramyfarouk81. (s. f.). <i>Student-Performance-Behavior</i> [Copia espejo del conjunto de datos]. GitHub. https://github.com/ramyfarouk81/Student-Performance-Behavior", "Smallx")]
    doc.build(story)


def draw_paragraph(canvas, text, x, y_top, width, font=BODY_FONT, size=15, color=INK, leading=None):
    style = ParagraphStyle("slide", fontName=font, fontSize=size, leading=leading or size*1.35,
                           textColor=color, alignment=TA_LEFT, spaceAfter=0)
    p = Paragraph(text, style)
    w, h = p.wrap(width, 1000)
    p.drawOn(canvas, x, y_top-h)
    return h


def make_presentation():
    path = OUT / "Presentacion.pdf"
    w, h = landscape(A4)
    c = __import__("reportlab.pdfgen.canvas", fromlist=["Canvas"]).Canvas(str(path), pagesize=(w,h), pageCompression=1)
    c.setTitle("Presentación - Predicción de rendimiento académico - caso 11")
    slides = [
        ("Predicción de rendimiento académico", ["LI22 - Proyecto de Machine Learning", "Escenario 11 | Jimenez Camacho Raul", "Regresión lineal - GMM - SARSA"], None),
        ("Pregunta y datos", ["5.000 registros y 23 variables académicas, demográficas y de hábitos.", "Objetivo supervisado: estimar Final_Score.", "Faltantes: asistencia 516, tareas 517, educación parental 1.794.", "La fuente advierte anonimización y sesgos añadidos."], "missing_values.png"),
        ("Preparación y exploración", ["Se excluyen identificadores personales.", "Total_Score y Grade quedan fuera de los predictores para evitar fuga.", "Mediana y moda para imputación; escalado y one-hot dentro de pipelines.", "Las correlaciones observadas con la nota final son cercanas a cero."], "eda_overview.png"),
        ("Regresión lineal", ["Partición: 4.000 entrenamiento / 1.000 prueba.", f"MAE {S['mae']:.2f} | RMSE {S['rmse']:.2f} | R² {S['r2']:.3f}", "R² negativo: en esta reserva, la media predice ligeramente mejor.", "Error cercano a 15 puntos: utilidad individual limitada."], "regression_holdout.png"),
        ("Perfiles con GMM", [f"BIC seleccionó {S['k']} componentes entre 2 y 10.", f"Silhouette {S['silhouette']:.3f}: separación débil.", f"Tamaños por componente: {S['cluster_sizes_text']}.", "Los perfiles son exploratorios y sus etiquetas arbitrarias."], "gmm_profiles.png"),
        ("Tutor simulado con SARSA", ["Estado: bandas de nota y asistencia.", "Acciones: repaso guiado, ejercicios y miniquiz.", "Recompensa: mejora simulada menos costo de esfuerzo.", f"Media recompensa primeros/últimos 50 episodios: {S['return_first']:.2f} / {S['return_last']:.2f}.", "Los resultados dependen de supuestos escritos, no son efecto real de tutoría."], "sarsa_rewards.png"),
        ("Lectura integrada", ["La regresión no generaliza con precisión suficiente.", "GMM describe perfiles con alta superposición.", "SARSA demuestra aprendizaje secuencial dentro de una simulación.", "Las tres métricas evalúan objetivos distintos."], None),
        ("Conclusiones y próximos pasos", ["Validar con datos de otro periodo o institución.", "Revisar cómo se construyen las calificaciones y probar alternativas.", "Medir sesgo y desempeño por grupos con salvaguardas éticas.", "Evaluar tutoría real de forma controlada y con supervisión humana.", "Referencias: James et al. (2021); Bishop (2006); Sutton & Barto (2018)."], None),
    ]
    for idx, (title, bullets, image_file) in enumerate(slides, start=1):
        c.setFillColor(colors.HexColor("#F5F8FB")); c.rect(0, 0, w, h, fill=1, stroke=0)
        c.setFillColor(NAVY); c.rect(0, h-1.12*cm, w, 1.12*cm, fill=1, stroke=0)
        c.setFillColor(colors.white); c.setFont(BOLD_FONT, 20); c.drawString(1.3*cm, h-.78*cm, title)
        c.setFillColor(BLUE); c.roundRect(1.3*cm, h-1.65*cm, 1.0*cm, .14*cm, .07*cm, fill=1, stroke=0)
        content_y = h-2.1*cm
        text_width = w*.48 if image_file else w-2.8*cm
        for bullet in bullets:
            c.setFillColor(TEAL); c.circle(1.55*cm, content_y-4, 3, fill=1, stroke=0)
            height = draw_paragraph(c, bullet, 1.9*cm, content_y, text_width-1.9*cm,
                                    size=15 if idx == 1 else 13.2, color=INK, leading=18)
            content_y -= height + .55*cm
        if image_file:
            c.drawImage(str(FIG / image_file), w*.56, 2.0*cm, width=w*.39, height=h-4.0*cm,
                        preserveAspectRatio=True, anchor="c", mask="auto")
        if idx == 1:
            c.setFillColor(GRAY); c.setFont(BODY_FONT, 12); c.drawCentredString(w/2, 2.2*cm, "Universidad del Valle | 30 de noviembre de 2026")
        c.setFillColor(GRAY); c.setFont(BODY_FONT, 8); c.drawRightString(w-1.0*cm, .65*cm, f"LI22 - {idx}/{len(slides)}")
        c.showPage()
    c.save()


if __name__ == "__main__":
    make_figures()
    make_report()
    make_presentation()
    print(f"Generated {OUT / 'Informe_final.pdf'}")
    print(f"Generated {OUT / 'Presentacion.pdf'}")

