# Predicción de rendimiento académico

Proyecto de Machine Learning del escenario 11 de LI22, asignado a **JIMENEZ CAMACHO RAUL**. Se estudia la estimación de la calificación final con regresión lineal, los perfiles académicos con Gaussian Mixture Models y la selección de actividades de apoyo mediante un tutor simulado que aprende con SARSA.

## Requisitos del dataset

El archivo completo `data/raw/Students_Grading_Dataset.csv` contiene 5.000 registros, 23 columnas, variables numéricas y categóricas, y valores faltantes en asistencia, promedio de tareas y nivel educativo parental. La fuente indicada es [Students Grading Dataset en Kaggle](https://www.kaggle.com/datasets/mahmoudelhemaly/students-grading-dataset). Se incluye una copia espejo publicada en [GitHub](https://github.com/ramyfarouk81/Student-Performance-Behavior) y su referencia se documenta en `data/raw/SOURCE.md`. `Students Performance Dataset-selected-columns.csv` es el archivo reducido que ya estaba en el repositorio y se conserva como referencia; el análisis principal usa el CSV completo.

## Ejecutar

Desde la raíz del repositorio, con las dependencias instaladas en `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1
jupyter lab
```

Ejecuta los cuadernos en orden, de `01_EDA.ipynb` a `06_model_comparison.ipynb`. El cuaderno 02 guarda `data/processed/students_model_ready.csv`. Las rutas se resuelven desde el repositorio, tanto si Jupyter se inicia en la raíz como desde `notebooks/`.

Los modelos tienen semillas fijas para resultados reproducibles. SARSA usa parámetros y transiciones simuladas para fines didácticos. No representa evidencia causal sobre intervenciones académicas reales.

## Estructura

```text
data/raw/          CSV original reducido y CSV completo de fuente
data/processed/    datos analíticos preparados por el cuaderno 02
notebooks/         EDA, preprocesamiento, modelos e integración
src/project.py     pipelines compartidos y entorno SARSA
docs/              instrucciones del curso y entregables del proyecto
```

## Entregables

- [Informe final en PDF](docs/Informe_final.pdf)
- [Presentación en PDF](docs/Presentacion.pdf)
- [Guía e instrucciones del curso](docs/LI22%20-%20Proyecto%20ML%20%2B%20exposicion.docx)

Para regenerar el informe y la presentación con los resultados actuales, ejecuta `python scripts/build_deliverables.py` desde la raíz. El generador requiere las dependencias indicadas en `requirements.txt`.

## Límites del análisis

Los registros están anonimizados y contienen datos faltantes. Se excluyen nombres, correo, identificador, `Total_Score` y `Grade` de los predictores de la regresión, y `Final_Score` y `Grade` del ajuste de GMM, para evitar fuga del objetivo supervisado. Las relaciones encontradas son descriptivas. Antes de usar predicciones o perfiles para apoyar decisiones sobre estudiantes se requerirían validación externa, revisión de sesgo, consentimiento y supervisión humana.
