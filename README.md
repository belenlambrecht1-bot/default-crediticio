# Predicción de Default Crediticio

Trabajo Práctico Integrador
Implementación de Modelos de Aprendizaje Automático - 2026
Universidad de Buenos Aires

## Objetivo

Desarrollar e implementar un modelo de Machine Learning
que permita anticipar incumplimientos de pago de clientes
de tarjetas de crédito, facilitando la gestión del riesgo
crediticio y la identificación de clientes que requieren
una revisión adicional.

## Fuente y adquisición de datos

Se utiliza el dataset público Default of Credit Card Clients,
disponible en UCI Machine Learning Repository.

- 30.000 registros.
- 23 variables predictoras.
- Variable objetivo: incumplimiento de pago durante el próximo mes.

Fuente:
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

La adquisición se realiza automáticamente mediante la librería
ucimlrepo, utilizando el identificador 350.

## Modelo seleccionado

- Algoritmo: Random Forest
- Versión: 1.0.0
- Fecha de empaquetado: 2026-12-07
- Python: 3.13.18
- Métrica principal: ROC-AUC.
- Empaquetado: MLflow.
- Seguimiento de experimentos: Comet ML (modo offline).
- Despliegue: procesamiento mensual por lotes.

El modelo incluye el pipeline completo de preparación de datos.

## Resultados del modelo

| Métrica | Offline | Producción |
|---|---:|---:|
| Accuracy | 0.7744 | 0.7947 |
| Recall | 0.5653 | 0.5958 |
| Precisión | 0.4916 | 0.5316 |
| F1-Score | 0.5259 | 0.5619 |
| ROC-AUC | 0.7696 | 0.8016 |
| Tasa de revisión | 25.45% | 24.77% |

## Cómo ejecutar el proyecto

### 1. Instalación de dependencias

Utilizar Python 3.13.18.

    pip install -r requirements.txt

Para generar el diagrama de arquitectura también se requiere
Graphviz instalado en el sistema operativo.

### 2. Ejecución del notebook

Abrir notebooks/integrador.ipynb en Google Colab
y ejecutar las celdas en orden.

El notebook incluye:

- Entendimiento del problema y arquitectura de datos.
- Adquisición automatizada de datos.
- Análisis exploratorio.
- Preparación de datos mediante un pipeline.
- Entrenamiento y selección de modelos.
- Optimización de hiperparámetros.
- Análisis de errores por subgrupos.
- Auditoría de equidad con Fairlearn.
- Registro de experimentos en Comet ML.
- Persistencia y empaquetado con MLflow.
- Despliegue y monitoreo.
- Interpretación global y local del modelo.
- Organización del trabajo mediante sprints y backlog.

### 3. Configuración de Comet ML

El proyecto se encuentra configurado en modo offline.

Los experimentos se almacenan en la carpeta comet_offline.

Para utilizar el modo online se requiere configurar una API Key
propia y el proyecto y workspace correspondientes, evitando
publicar las credenciales en el repositorio.

### 4. Predicciones por lotes

Desde la raíz del repositorio, ejecutar:

    python predecir_lote.py clientes_mes.csv predicciones_mes.csv

El archivo de entrada debe contener el identificador id_cliente
y las 23 variables predictoras requeridas por el modelo.

El archivo clientes_mes.csv se genera durante la ejecución
del notebook.

No es necesario volver a entrenar el modelo para realizar
predicciones sobre nuevos datos, siempre que se disponga
de la carpeta model y de un archivo de entrada válido.

### 5. Resultados y bitácora

El proceso genera:

- predicciones_mes.csv: predicción de default, probabilidad
  estimada e indicador de revisión crediticia.

- bitacora_predicciones.csv: registro histórico de las
  predicciones, datos de entrada, fecha, versión del modelo
  y tiempo promedio de procesamiento.

## Monitoreo del modelo

- Comparación de métricas offline y producción.
- Intervalos de confianza mediante Wilson y Bootstrap.
- Detección de desvíos mediante PSI, CSI y Wasserstein.
- Clasificador de dominio.
- Escenario simulado de deterioro crediticio.
- Criterios de alerta y reentrenamiento.

## Interpretación del modelo

Se utiliza importancia por permutación para la interpretación
global y perturbación de variables para explicar tres
predicciones individuales.

## Seguridad y reproducibilidad

Las credenciales y los archivos operativos con información
individual de clientes se excluyen del repositorio.

Los datos y resultados pueden regenerarse mediante la
ejecución del notebook.

Solo deben cargarse modelos serializados provenientes
de fuentes confiables.

## Alcance y limitaciones

El proyecto constituye una simulación académica de un proceso
de gestión del riesgo crediticio.

Los datos corresponden a una cartera histórica de clientes
de Taiwán, por lo que los resultados no son necesariamente
extrapolables a otros mercados o contextos económicos.

El lote de producción fue reservado del dataset original
y no representa una validación temporal real.

El modelo funciona como herramienta de apoyo a la toma
de decisiones y no como un mecanismo automático de
aprobación o rechazo crediticio.
