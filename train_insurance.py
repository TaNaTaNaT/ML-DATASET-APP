import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import joblib

# Cargar dataset
df = pd.read_csv("data/insurance.csv")

# Convertir variables categóricas a numéricas
df = pd.get_dummies(df, drop_first=True)

# Separar variables
X = df.drop("charges", axis=1)
y = df["charges"]

# Dividir datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Modelo 1: Regresión Lineal
lr = LinearRegression()
lr.fit(X_train, y_train)
joblib.dump(lr, "models/insurance_model.pkl")

# Modelo 2: Random Forest (comparativo)
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
joblib.dump(rf, "models/insurance_rf_model.pkl")

# Guardar orden de columnas usado en entrenamiento
columns_order = X.columns.tolist()
joblib.dump(columns_order, "models/insurance_columns.pkl")

print("✅ Modelos de seguro médico entrenados y guardados en /models/")
