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
- Fecha de empaquetado: 2026-12-10
- Python: 3.13.18
- Métrica principal: ROC-AUC.
- Empaquetado: MLflow.
- Seguimiento de experimentos: Comet ML (modo offline).
- Despliegue: procesamiento mensual por lotes y aplicación web con Streamlit.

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
- Despliegue por lotes y en tiempo real mediante Streamlit.
- Prueba de humo de la aplicación web.
- Monitoreo del modelo.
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

El proceso por lotes genera:

- predicciones_mes.csv: predicción de default, probabilidad
  estimada e indicador de revisión crediticia.

- bitacora_predicciones.csv: registro histórico de las
  predicciones, datos de entrada, fecha, versión del modelo
  y tiempo promedio de procesamiento.

### 6. Aplicación web con Streamlit

Como complemento al procesamiento por lotes, se desarrolla
una aplicación web que permite realizar predicciones de
incumplimiento crediticio mediante una interfaz interactiva.
La aplicación se encuentra publicada en Streamlit Community Cloud y está disponible en el siguiente enlace:

https://default-crediticio-uba.streamlit.app/

Desde la raíz del repositorio, ejecutar:

    streamlit run app.py

La aplicación recupera el modelo previamente entrenado y
empaquetado con MLflow desde la carpeta model/ y utiliza
el archivo app_config.json para configurar el formulario.

La aplicación permite:

- Evaluar clientes individuales mediante un formulario interactivo.
- Procesar lotes de clientes mediante archivos CSV.
- Descargar una plantilla con las variables requeridas.
- Validar las entradas mediante la firma de MLflow.
- Visualizar la probabilidad estimada de incumplimiento.
- Identificar clientes que requieren revisión crediticia.
- Descargar las predicciones del lote.
- Descargar la bitácora de auditoría de cada evaluación.

A diferencia del script por lotes, la aplicación web genera
bitácoras descargables por ejecución, sin mantener un registro
histórico acumulativo en el servidor.

Ambas modalidades de despliegue utilizan el mismo modelo
Random Forest previamente entrenado, sin necesidad de
realizar un nuevo entrenamiento.

### 7. Validación de la aplicación web

Se realiza una prueba de humo mediante AppTest de Streamlit
para verificar:

- El correcto inicio de la aplicación.
- La recuperación del modelo empaquetado con MLflow.
- La ejecución de una predicción individual.
- La visualización de la clasificación y de la probabilidad
  estimada de incumplimiento.

Esta prueba permite detectar errores básicos de integración
antes de publicar la aplicación en Streamlit Community Cloud.
Una vez publicada la aplicación en Streamlit Community Cloud, se verificó el correcto funcionamiento de ambas modalidades de predicción.

**Predicción individual:**

- Probabilidad estimada de incumplimiento: 25,38 %.
- Clasificación: No Default (0).
- Sin derivación a revisión crediticia.

**Predicción por lotes:**

- Clientes evaluados: 3.000.
- Clientes derivados a revisión crediticia: 743.
- Clientes sin derivación a revisión: 2.257.
- Tasa de revisión crediticia: 24,77 %.

Los resultados agregados coinciden con los obtenidos previamente en Google Colab, aportando evidencia de la reproducibilidad del modelo en un entorno independiente.

Asimismo, se verificó la descarga de los archivos de predicciones y de la bitácora de auditoría generados por la aplicación.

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

La aplicación web es de uso exclusivamente académico y
no debe utilizarse para procesar información confidencial
de clientes reales.

## Alcance y limitaciones

El proyecto constituye una simulación académica de un proceso
de gestión del riesgo crediticio.

Los datos corresponden a una cartera histórica de clientes
de Taiwán, por lo que los resultados no son necesariamente
extrapolables a otros mercados o contextos económicos.

El lote de producción fue reservado del dataset original
y no representa una validación temporal real.

Las probabilidades estimadas por el modelo no fueron
calibradas.

El modelo funciona como herramienta de apoyo a la toma
de decisiones y no como un mecanismo automático de
aprobación o rechazo crediticio.
