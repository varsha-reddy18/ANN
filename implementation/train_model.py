from pathlib import Path
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# =========================
# PATHS
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Churn_Modelling.csv"

MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# =========================
# LOAD DATA
# =========================

df = pd.read_csv(DATA_PATH)

df.drop(
    columns=["RowNumber", "CustomerId", "Surname"],
    inplace=True
)

# =========================
# ENCODING
# =========================

geo_encoder = LabelEncoder()
df["Geography"] = geo_encoder.fit_transform(df["Geography"])

gender_encoder = LabelEncoder()
df["Gender"] = gender_encoder.fit_transform(df["Gender"])

pickle.dump(
    geo_encoder,
    open(MODELS_DIR / "geography_encoder.pkl", "wb")
)

pickle.dump(
    gender_encoder,
    open(MODELS_DIR / "gender_encoder.pkl", "wb")
)

# =========================
# SPLIT
# =========================

X = df.drop("Exited", axis=1)
y = df["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# SCALING
# =========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

pickle.dump(
    scaler,
    open(MODELS_DIR / "scaler.pkl", "wb")
)

# =========================
# ANN MODEL
# =========================

model = Sequential()

model.add(Dense(16, activation="relu",
                input_shape=(X_train.shape[1],)))

model.add(Dense(8, activation="relu"))

model.add(Dense(1, activation="sigmoid"))

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.1
)

# =========================
# SAVE MODEL
# =========================

model.save(MODELS_DIR / "ann_model.keras")

print("Model Saved Successfully")