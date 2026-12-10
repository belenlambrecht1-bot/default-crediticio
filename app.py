"""Aplicación de predicción de default crediticio con Random Forest y MLflow."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import streamlit as st

# Rutas relativas a la carpeta de la aplicación
CARPETA = Path(__file__).parent

st.set_page_config(
    page_title="Predicción de Default Crediticio",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# 1. ETIQUETAS DE LAS VARIABLES
# =====================================================

ETIQUETAS = {
    "LIMIT_BAL": "Límite de crédito (NTD)",
    "SEX": "Sexo",
    "EDUCATION": "Nivel educativo",
    "MARRIAGE": "Estado civil",
    "AGE": "Edad",
    "PAY_0": "Estado de pago - Septiembre",
    "PAY_2": "Estado de pago - Agosto",
    "PAY_3": "Estado de pago - Julio",
    "PAY_4": "Estado de pago - Junio",
    "PAY_5": "Estado de pago - Mayo",
    "PAY_6": "Estado de pago - Abril",
    "BILL_AMT1": "Facturación - Septiembre (NTD)",
    "BILL_AMT2": "Facturación - Agosto (NTD)",
    "BILL_AMT3": "Facturación - Julio (NTD)",
    "BILL_AMT4": "Facturación - Junio (NTD)",
    "BILL_AMT5": "Facturación - Mayo (NTD)",
    "BILL_AMT6": "Facturación - Abril (NTD)",
    "PAY_AMT1": "Pago realizado - Septiembre (NTD)",
    "PAY_AMT2": "Pago realizado - Agosto (NTD)",
    "PAY_AMT3": "Pago realizado - Julio (NTD)",
    "PAY_AMT4": "Pago realizado - Junio (NTD)",
    "PAY_AMT5": "Pago realizado - Mayo (NTD)",
    "PAY_AMT6": "Pago realizado - Abril (NTD)"
}

# Etiquetas descriptivas para las categorías
OPCIONES = {
    "SEX": {
        1: "Hombre",
        2: "Mujer"
    },
    "EDUCATION": {
        0: "No documentado (0)",
        1: "Posgrado",
        2: "Universidad",
        3: "Secundaria",
        4: "Otros",
        5: "No documentado (5)",
        6: "No documentado (6)"
    },
    "MARRIAGE": {
        0: "No documentado",
        1: "Casado/a",
        2: "Soltero/a",
        3: "Otros"
    }
}

# =====================================================
# 2. CARGAR MODELO Y CONFIGURACIÓN
# =====================================================

@st.cache_resource
def cargar_modelos():

    modelo_validado = mlflow.pyfunc.load_model(
        str(CARPETA / "model")
    )

    modelo_sklearn = mlflow.sklearn.load_model(
        str(CARPETA / "model")
    )

    return modelo_validado, modelo_sklearn


@st.cache_data
def cargar_config():
    with open(
        CARPETA / "app_config.json",
        encoding="utf-8"
    ) as f:
        return json.load(f)


modelo, modelo_sklearn = cargar_modelos()
cfg = cargar_config()

COLUMNAS = cfg["columnas"]

# Variables monetarias requeridas como float por MLflow
COLUMNAS_MONETARIAS = [
    "LIMIT_BAL",
    *[f"BILL_AMT{i}" for i in range(1, 7)],
    *[f"PAY_AMT{i}" for i in range(1, 7)]
]

# =====================================================
# 3. FUNCIONES AUXILIARES
# =====================================================

def preparar_entrada(datos):

    entrada = datos[COLUMNAS].copy()

    for col in COLUMNAS:

        valores = pd.to_numeric(
            entrada[col], errors="raise"
        )

        if not np.isfinite(valores).all():
            raise ValueError(
                f"{col} contiene valores nulos o infinitos."
            )

        if col in COLUMNAS_MONETARIAS:
            entrada[col] = valores.astype(float)

        else:
            if not (valores % 1 == 0).all():
                raise ValueError(
                    f"{col} debe contener valores enteros."
                )

            entrada[col] = valores.astype("int64")

    return entrada


def predecir(datos):

    entrada = preparar_entrada(datos)

    inicio = time.perf_counter()

    # Predicción con validación de la firma MLflow
    predicciones = modelo.predict(entrada)

    # Probabilidad estimada de default
    indice_positivo = list(
        modelo_sklearn.classes_
    ).index(cfg["clase_positiva"])

    probabilidades = modelo_sklearn.predict_proba(
        entrada
    )[:, indice_positivo]

    ms_por_caso = (
        (time.perf_counter() - inicio) * 1000
        / len(entrada)
    )

    resultados = pd.DataFrame({
        "prediccion_default": predicciones,
        "probabilidad_default": probabilidades,
        "revision_crediticia": np.where(
            predicciones == 1, "Sí", "No"
        )
    })

    # Generar bitácora de la ejecución
    bitacora = pd.DataFrame({
        "fecha_hora": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),

        "version_modelo": cfg["version_modelo"],

        "entrada": [
            json.dumps(r, default=str)
            for r in entrada.to_dict(orient="records")
        ],

        "prediccion_default": predicciones,

        "probabilidad_default": probabilidades,

        "revision_crediticia": resultados[
            "revision_crediticia"
        ],

        "ms_por_caso": round(ms_por_caso, 4)
    })

    if "id_cliente" in datos.columns:
        resultados.insert(
            0, "id_cliente",
            datos["id_cliente"].to_numpy()
        )

        bitacora["id_cliente"] = (
            datos["id_cliente"].to_numpy()
        )

    return resultados, bitacora


def mostrar_resultado(prediccion, probabilidad):

    st.metric(
        "Probabilidad estimada de default",
        f"{probabilidad:.2%}"
    )

    if prediccion == 1:
        st.warning(
            "Predicción: Default — Requiere revisión crediticia"
        )
    else:
        st.info(
            "Predicción: No Default — Sin derivación a revisión"
        )

    st.progress(float(probabilidad))

# =====================================================
# 4. BARRA LATERAL
# =====================================================

with st.sidebar:

    st.header("Ficha del modelo")

    st.write(f"**Versión:** {cfg['version_modelo']}")

    st.write(
        f"**Fecha de empaquetado:** "
        f"{cfg['fecha_empaquetado']}"
    )

    st.write("**Algoritmo:** Random Forest")

    st.subheader("Métricas offline")

    for nombre, valor in cfg["metricas_prueba"].items():
        st.metric(nombre.upper(), f"{valor:.4f}")

    st.caption(
        "Datos históricos de clientes de tarjetas "
        "de crédito de Taiwán (UCI, 2005)."
    )

    st.caption("Uso exclusivamente académico.")

# =====================================================
# 5. PANTALLA PRINCIPAL
# =====================================================

st.title("📊 Predicción de Default Crediticio")

st.write(
    "Estima el riesgo de incumplimiento de pago "
    "durante el próximo mes mediante un modelo "
    "Random Forest empaquetado con MLflow."
)

st.caption(
    "Herramienta de apoyo a la revisión crediticia. "
    "No constituye una decisión automática de crédito."
)

tab_caso, tab_lote = st.tabs([
    "Predicción individual",
    "Predicción por lotes (CSV)"
])

# =====================================================
# 6. PREDICCIÓN INDIVIDUAL
# =====================================================

with tab_caso:

    st.subheader("Datos del cliente")

    with st.form("formulario"):

        col_izq, col_der = st.columns(2)

        caso = {}

        for i, col in enumerate(COLUMNAS):

            destino = col_izq if i % 2 == 0 else col_der

            etiqueta = ETIQUETAS.get(col, col)

            if col in cfg["categoricas"]:

                info = cfg["categoricas"][col]

                caso[col] = destino.selectbox(
                    etiqueta,
                    info["opciones"],
                    index=info["opciones"].index(
                        info["default"]
                    ),
                    format_func=lambda v, c=col:
                        OPCIONES.get(c, {}).get(v, str(v))
                )

            else:

                info = cfg["numericas"][col]

                caso[col] = destino.number_input(
                    etiqueta,
                    min_value=info["min"],
                    max_value=info["max"],
                    value=info["default"],
                    step=1
                )

        enviado = st.form_submit_button(
            "Evaluar riesgo crediticio",
            type="primary"
        )

    if enviado:

        try:

            entrada = pd.DataFrame([caso])

            resultados, bitacora = predecir(entrada)

            st.session_state["resultado_individual"] = (
                resultados, bitacora, entrada
            )

        except Exception as error:

            st.session_state.pop(
                "resultado_individual", None
            )

            st.error(f"Error en la predicción: {error}")

    if "resultado_individual" in st.session_state:

        resultados, bitacora, entrada = (
            st.session_state["resultado_individual"]
        )

        mostrar_resultado(
            resultados["prediccion_default"].iloc[0],
            resultados["probabilidad_default"].iloc[0]
        )

        with st.expander("Ver datos enviados al modelo"):
            st.dataframe(entrada, hide_index=True)

        st.download_button(
            "Descargar bitácora individual",
            bitacora.to_csv(index=False),
            file_name="bitacora_individual.csv",
            mime="text/csv"
        )

# =====================================================
# 7. PREDICCIÓN POR LOTES
# =====================================================

with tab_lote:

    st.subheader("Evaluación de una cartera de clientes")

    st.write(
        "Cargá un archivo CSV con las 23 variables "
        "predictoras requeridas por el modelo."
    )

    # Generar plantilla de ejemplo
    plantilla = pd.DataFrame([{
        c: (
            cfg["categoricas"][c]["default"]
            if c in cfg["categoricas"]
            else cfg["numericas"][c]["default"]
        )
        for c in COLUMNAS
    }])

    st.download_button(
        "Descargar plantilla CSV",
        plantilla.to_csv(index=False),
        file_name="plantilla_clientes.csv",
        mime="text/csv"
    )

    archivo = st.file_uploader(
        "Cargar lote de clientes",
        type="csv"
    )

    if archivo is not None:

        try:

            lote = pd.read_csv(archivo)

            faltantes = [
                c for c in COLUMNAS
                if c not in lote.columns
            ]

            if faltantes:

                st.error(
                    "Faltan columnas: "
                    + ", ".join(faltantes)
                )

            elif lote.empty:

                st.error("El archivo no contiene registros.")

            else:

                resultados, bitacora = predecir(lote)

                total = len(resultados)

                revisiones = int(
                    resultados["prediccion_default"].sum()
                )

                tasa_revision = revisiones / total

                c1, c2, c3 = st.columns(3)

                c1.metric("Clientes evaluados", total)

                c2.metric(
                    "Clientes para revisión",
                    revisiones
                )

                c3.metric(
                    "Tasa de revisión",
                    f"{tasa_revision:.2%}"
                )

                st.subheader("Distribución de predicciones")

                distribucion = (
                    resultados["prediccion_default"]
                    .map({
                        0: "No Default",
                        1: "Default"
                    })
                    .value_counts()
                )

                st.bar_chart(distribucion)

                st.subheader("Resultados")

                st.dataframe(
                    resultados.head(100),
                    hide_index=True
                )

                st.download_button(
                    "Descargar predicciones",
                    resultados.to_csv(index=False),
                    file_name="predicciones_streamlit.csv",
                    mime="text/csv"
                )

                st.download_button(
                    "Descargar bitácora",
                    bitacora.to_csv(index=False),
                    file_name="bitacora_streamlit.csv",
                    mime="text/csv"
                )

        except Exception as error:

            st.error(
                f"El modelo rechazó los datos: {error}"
            )
