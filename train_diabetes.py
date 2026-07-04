import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import joblib
import numpy as np

# Cargar dataset
df = pd.read_csv('data/diabetes.csv')

# Normalizar nombres de columnas
df.columns = df.columns.str.lower().str.strip()

# Separar variables (X) y la variable objetivo (y)
X = df.drop('outcome', axis=1)
y = df['outcome']

# Dividir los datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Modelo 1: Regresión Logística
logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train, y_train)
joblib.dump(logreg, 'models/diabetes_model.pkl')

# Modelo 2: Random Forest (para comparación)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
joblib.dump(rf, 'models/diabetes_rf_model.pkl')

# Calcular umbral ideal basado en F1-score
probs = logreg.predict_proba(X_test)[:, 1]
thresholds = np.linspace(0, 1, 101)
f1_scores = [f1_score(y_test, (probs > t).astype(int)) for t in thresholds]
best_threshold = thresholds[np.argmax(f1_scores)]

print("✅ Modelos de diabetes entrenados y guardados en /models/")
print(f"📊 Umbral ideal para la predicción de diabetes: {best_threshold:.2f}")
