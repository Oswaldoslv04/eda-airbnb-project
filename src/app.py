from utils import db_connect
engine = db_connect()

# your code here
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
 
# 1. Cargar datos
df = pd.read_csv("data/raw/AB_NYC_2019.csv")

# 2. Limpieza básica
df = df.drop(["id", "host_id", "name", "host_name", "last_review"], axis=1)
df["reviews_per_month"] = df["reviews_per_month"].fillna(0)

# Tratamiento simple de outliers
df = df[(df["price"] > 0) & (df["price"] < 500)]

# 3. División train/test
train, test = train_test_split(df, test_size=0.2, random_state=42)

# 4. Separar X y, y
X_train = train.drop(columns=["price"])
y_train = train["price"]

X_test = test.drop(columns=["price"])
y_test = test["price"]

# 5. Selección de variables
num_cols = X_train.select_dtypes(include="number").columns
cat_cols = X_train.select_dtypes(include=["object", "string", "category"]).columns

# 6. Transformador
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    ],
    remainder="drop"
)

# 7. Transformación
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 8. Convertir a DataFrame
X_train_processed = pd.DataFrame(X_train_processed)
X_test_processed = pd.DataFrame(X_test_processed)

# 9. Guardar resultados
X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)

y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)