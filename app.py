import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==============================
# CONFIGURACIÓN INICIAL
# ==============================
st.set_page_config(page_title="Proyecto IA - Predicciones Médicas", page_icon="🧠", layout="centered")
st.title("🧠 Proyecto 2 - Modelos de IA Médica")
st.write("Selecciona qué modelo deseas probar y completa los datos solicitados.")

# ==============================
# CARGA DE MODELOS
# ==============================
@st.cache_resource
def cargar_modelos():
    modelos = {
        "diabetes_lr": joblib.load("models/diabetes_model.pkl"),
        "diabetes_rf": joblib.load("models/diabetes_rf_model.pkl"),
        "insurance_lr": joblib.load("models/insurance_model.pkl"),
        "insurance_rf": joblib.load("models/insurance_rf_model.pkl"),
        "insurance_columns": joblib.load("models/insurance_columns.pkl")
    }
    return modelos

modelos = cargar_modelos()

# ==============================
# MENÚ DE SELECCIÓN
# ==============================
opcion = st.sidebar.selectbox(
    "Selecciona un modelo:",
    ["Predicción de Diabetes", "Costo de Seguro Médico"]
)

# ==============================
# MODELO: DIABETES
# ==============================
if opcion == "Predicción de Diabetes":
    st.header("🩸 Predicción de Diabetes (Regresión Logística y Random Forest)")
    pregnancies = st.number_input("Embarazos", 0, 20, 1)
    glucose = st.number_input("Glucosa", 0, 300, 120)
    blood_pressure = st.number_input("Presión Arterial", 0, 200, 70)
    skin_thickness = st.number_input("Grosor de Piel", 0, 100, 20)
    insulin = st.number_input("Insulina", 0, 1000, 85)
    bmi = st.number_input("Índice de Masa Corporal (BMI)", 0.0, 70.0, 25.0)
    dpf = st.number_input("Función de Pedigrí de Diabetes", 0.0, 3.0, 0.5)
    age = st.number_input("Edad", 0, 120, 33)

    if st.button("🔍 Predecir Diabetes"):
        data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                          insulin, bmi, dpf, age]])
        logreg = modelos["diabetes_lr"]
        rf = modelos["diabetes_rf"]

        prob = logreg.predict_proba(data)[0][1]
        pred = (prob > 0.47).astype(int)  # Umbral ideal obtenido en entrenamiento

        st.subheader("Resultados del Modelo de Regresión Logística:")
        st.write(f"Probabilidad estimada de diabetes: **{prob:.2f}**")
        st.write(f"Predicción final (umbral 0.47): {'✅ Positivo' if pred==1 else '❌ Negativo'}")

        rf_pred = rf.predict(data)[0]
        st.subheader("Comparación con Random Forest:")
        st.write(f"Predicción del modelo RF: {'✅ Positivo' if rf_pred==1 else '❌ Negativo'}")

# ==============================
# MODELO: SEGURO MÉDICO
# ==============================
elif opcion == "Costo de Seguro Médico":
    st.header("💰 Predicción del Costo del Seguro Médico (Regresión Lineal y Random Forest)")
    age = st.number_input("Edad", 18, 100, 30)
    bmi = st.number_input("Índice de Masa Corporal (BMI)", 10.0, 60.0, 25.0)
    children = st.number_input("Número de hijos", 0, 10, 0)
    smoker = st.selectbox("¿Fuma?", ["No", "Sí"])
    sex = st.selectbox("Sexo", ["Masculino", "Femenino"])
    region = st.selectbox("Región", ["northeast", "northwest", "southeast", "southwest"])

    if st.button("💡 Calcular Costo Estimado"):
        df_input = pd.DataFrame({
            "age": [age],
            "bmi": [bmi],
            "children": [children],
            "smoker_yes": [1 if smoker == "Sí" else 0],
            "sex_male": [1 if sex == "Masculino" else 0],
            "region_northwest": [1 if region == "northwest" else 0],
            "region_southeast": [1 if region == "southeast" else 0],
            "region_southwest": [1 if region == "southwest" else 0],
        })

        # Completar columnas faltantes y reordenar según entrenamiento
        columns_order = modelos["insurance_columns"]
        for col in columns_order:
            if col not in df_input.columns:
                df_input[col] = 0
        df_input = df_input[columns_order]

        lr = modelos["insurance_lr"]
        rf = modelos["insurance_rf"]

        lr_pred = lr.predict(df_input)[0]
        rf_pred = rf.predict(df_input)[0]

        st.subheader("Resultados del Modelo de Regresión Lineal:")
        st.write(f"💵 Costo estimado: **${lr_pred:,.2f}**")

        st.subheader("Comparación con Random Forest:")
        st.write(f"💰 Costo estimado (RF): **${rf_pred:,.2f}**")

