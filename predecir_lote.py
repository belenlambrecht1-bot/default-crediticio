
"""
Proceso mensual por lotes:
python predecir_lote.py clientes.csv predicciones.csv
"""

import json
import os
import sys
import time

from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
import pandas as pd

# 1. Definir archivos de entrada y salida
if len(sys.argv) != 3:
    raise ValueError(
        "Uso: python predecir_lote.py clientes.csv predicciones.csv"
    )

entrada, salida = sys.argv[1], sys.argv[2]

# 2. Cargar el modelo empaquetado en MLflow
modelo = mlflow.pyfunc.load_model("model")
modelo_sklearn = mlflow.sklearn.load_model("model")

version = modelo.metadata.metadata["version"]

# Columnas requeridas por la firma del modelo
columnas = modelo.metadata.get_input_schema().input_names()

# 3. Leer el lote de clientes
clientes = pd.read_csv(entrada)

if clientes.empty:
    raise ValueError("El lote no contiene clientes.")

# Validar columnas requeridas
faltantes = [c for c in columnas if c not in clientes.columns]

if faltantes:
    raise ValueError(f"Faltan columnas obligatorias: {faltantes}")

# Validar identificador
if "id_cliente" not in clientes.columns:
    raise ValueError("El lote debe contener la columna id_cliente.")

if clientes["id_cliente"].isna().any():
    raise ValueError("Existen identificadores de clientes nulos.")

if clientes["id_cliente"].duplicated().any():
    raise ValueError("Existen identificadores de clientes duplicados.")

# 4. Ejecutar predicciones y medir tiempo
inicio = time.perf_counter()

clientes["prediccion_default"] = modelo.predict(
    clientes[columnas]
)

clientes["probabilidad_default"] = modelo_sklearn.predict_proba(
    clientes[columnas]
)[:, 1]

ms_por_caso = (
    (time.perf_counter() - inicio) * 1000 / len(clientes)
)

# 5. Generar indicador para el área de Riesgo Crediticio
clientes["revision_crediticia"] = clientes[
    "prediccion_default"
].map({1: "Sí", 0: "No"})

# Guardar resultados del lote
clientes[[
    "id_cliente",
    "prediccion_default",
    "probabilidad_default",
    "revision_crediticia"
]].to_csv(salida, index=False)

# 6. Bitácora: una fila por predicción
bitacora = pd.DataFrame({
    "fecha_hora": datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    ),
    "version_modelo": version,
    "id_cliente": clientes["id_cliente"],
    "entrada": [
        json.dumps(r, default=str)
        for r in clientes[columnas].to_dict(orient="records")
    ],
    "prediccion_default": clientes["prediccion_default"],
    "probabilidad_default": clientes["probabilidad_default"],
    "revision_crediticia": clientes["revision_crediticia"],
    "ms_por_caso": round(ms_por_caso, 4)
})

# Guardar bitácora acumulativa
archivo = "bitacora_predicciones.csv"

bitacora.to_csv(
    archivo,
    mode="a",
    index=False,
    header=not os.path.exists(archivo)
)

# 7. Resumen de la ejecución
print(
    f"{len(clientes):,} predicciones · "
    f"{(clientes['prediccion_default'] == 1).sum():,} "
    f"clientes para revisión crediticia · "
    f"{ms_por_caso:.3f} ms por caso · "
    f"modelo v{version}"
)
