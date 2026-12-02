# Rendimiento académico — Proyecto LI22

Proyecto del **escenario 11**, asignado a **JIMENEZ CAMACHO RAUL**. Compara tres enfoques de aprendizaje automático con un conjunto de datos sobre notas, asistencia, actividades y hábitos de estudio.

## Qué hace el proyecto

1. **Regresión lineal:** estima `Final_Score` a partir de datos académicos disponibles.
2. **Gaussian Mixture Models (GMM):** explora perfiles académicos sin usar `Final_Score` ni `Grade` como entradas.
3. **SARSA:** aprende qué actividad de refuerzo elegir en un entorno educativo simulado.

El CSV completo tiene 5.000 filas y 23 columnas (12 numéricas y 11 categóricas). Hay valores faltantes que requieren tratamiento. El publicador afirma que son registros reales de un proveedor privado y reconoce que añadió sesgo y enmascaró algunas columnas; no documenta el muestreo. El archivo original incluye ID, nombres y correo, así que se excluyen del modelo y del CSV procesado. No publiques el CSV hasta revisar sus términos y permisos de privacidad. La procedencia se documenta en [data/raw/SOURCE.md](data/raw/SOURCE.md).

## Estructura

```text
data/raw/          archivos fuente y nota de procedencia
data/processed/    tabla analítica creada por el cuaderno 02
notebooks/         seis cuadernos en el orden del análisis
src/project.py     pipelines de regresión y GMM, entorno y entrenamiento SARSA
scripts/           generador de figuras, informe y presentación
docs/              informe, presentación, guion y requisitos del curso
requirements.txt   dependencias fijadas para reproducir el proyecto
```

## Ejecutar en Windows

El entorno y los paquetes se mantienen dentro de `.venv/` en la raíz del repositorio. Desde PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
jupyter lab
```

Ejecuta los notebooks en orden, de `01_EDA.ipynb` a `06_model_comparison.ipynb`. El cuaderno 02 guarda `data/processed/students_model_ready.csv`, que conserva 16 predictores y `Final_Score`; los nombres, correo e identificador personal no se incluyen.

Para volver a generar las figuras, el PDF del informe y el PDF de la presentación:

```powershell
python scripts\build_deliverables.py
```

El generador calcula de nuevo los tres modelos con semillas fijas y guarda las figuras en `docs/figures/`. El guion editable se mantiene en `docs/Guion_exposicion.md` y no se sobrescribe al volver a generar los PDF.

## Resultados de esta ejecución

- **Regresión:** MAE = 14.944, RMSE = 17.127 y R² = −0.006 en una reserva aleatoria de 1.000 filas. El resultado es débil; R² negativo indica que predecir la media de entrenamiento habría sido mejor en esa reserva.
- **GMM:** BIC selecciona 6 componentes entre K=2 y K=10. Silhouette = 0.045, por lo que los componentes se solapan mucho y son solo perfiles exploratorios.
- **SARSA:** 700 episodios. La recompensa media de los primeros 50 fue 1.505 y de los últimos 50 fue 1.481. No se observa una mejora sostenida entre esas ventanas.

En SARSA, las mejoras de nota, los costos y el ruido son supuestos programados para mostrar la interacción estado–acción–recompensa. No son estimaciones de tutorías reales ni evidencia causal.

## Entregables

- [Informe final](docs/informe_final.pdf)
- [Presentación](docs/presentacion.pdf)
- [Guion para exponer y responder preguntas](docs/Guion_exposicion.md)
- [Revisión de requisitos del curso](docs/Revision_requisitos.md)
- [Instrucciones del curso](docs/LI22%20-%20Proyecto%20ML%20%2B%20exposicion.docx)

## Límites y tareas externas pendientes

La aceptación y reserva del dataset debe confirmarse con el docente, tal como pide la guía. Antes de publicar el repositorio también se deben revisar los términos de uso y la distribución del CSV. El envío del enlace al docente y la publicación en GitHub son acciones externas que quedan pendientes.

Las relaciones son descriptivas. Se requiere validación en otra institución o periodo, revisión de sesgo y supervisión humana antes de considerar cualquier apoyo a decisiones académicas.
