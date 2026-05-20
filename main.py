"""
Predictive Analytics Assignment Solution
MDA611 Assignment 2 (Python)

Required files in the same folder:
- customer_model_table_dirty.csv
- customer_transactions_dirty.csv
"""

from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Optional LSTM support
HAS_TF = True
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.utils import to_categorical
except Exception:
    HAS_TF = False

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
MODEL_FILE = BASE_DIR / "customer_model_table_dirty.csv"
TX_FILE = BASE_DIR / "customer_transactions_dirtyv1.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def standardize_text(s):
    if pd.isna(s):
        return np.nan
    t = str(s).strip().lower()
    mapping = {
        "in store": "In-Store",
        "instore": "In-Store",
        "in-store": "In-Store",
        "online": "Online",
        "morning": "Morning",
        "afternoon": "Afternoon",
        "evening": "Evening",
        "male": "Male",
        "female": "Female",
    }
    return mapping.get(t, str(s).strip().title())


def clean_dataframe(df):
    df = df.copy().drop_duplicates()

    # Standardize common categorical labels
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(standardize_text)

    # Clip numeric outliers to 1st-99th percentile
    for col in df.select_dtypes(include=np.number).columns:
        q1 = df[col].quantile(0.01)
        q99 = df[col].quantile(0.99)
        df[col] = df[col].clip(q1, q99)

    return df


def eda_summary(df, name):
    print(f"\n=== {name} ===")
    print("Shape:", df.shape)
    print("Missing values:")
    print(df.isna().sum().sort_values(ascending=False).head(10))
    print("Duplicate rows:", df.duplicated().sum())


def run_random_forest():
    print("\nRunning Random Forest...")
    df = pd.read_csv(MODEL_FILE)
    eda_summary(df, "customer_model_table_dirty.csv")
    df = clean_dataframe(df)

    if "time_slot" not in df.columns:
        raise ValueError("Target column 'time_slot' not found.")

    # Drop columns with all unique IDs
    id_like = [c for c in df.columns if "id" in c.lower()]
    X = df.drop(columns=["time_slot"] + [c for c in id_like if c in df.columns], errors="ignore")
    y = df["time_slot"]
 
    # Time-based split = keep order
    split_index = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]), cat_cols)
        ]
    )

    model = Pipeline([
        ("prep", preprocessor),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Feature importance
    prep = model.named_steps["prep"]
    rf = model.named_steps["rf"]
    feature_names = prep.get_feature_names_out()
    importance = (
        pd.Series(rf.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
        .head(10)
    )
    print("\nTop 10 Features:")
    print(importance)

    importance.to_csv(OUTPUT_DIR / "random_forest_top_features.csv")

    cm = confusion_matrix(y_test, y_pred)
    pd.DataFrame(cm).to_csv(OUTPUT_DIR / "random_forest_confusion_matrix.csv", index=False)


def run_lstm():
    print("\nRunning LSTM...")
    if not HAS_TF:
        print("TensorFlow not installed. Skipping LSTM.")
        return

    df = pd.read_csv(TX_FILE)
    eda_summary(df, "customer_transactions_dirty.csv")
    df = clean_dataframe(df)

    # Find likely columns
    channel_col = "Channel" if "Channel" in df.columns else "channel"
    customer_col = next((c for c in df.columns if "customer" in c.lower()), None)
    date_col = next((c for c in df.columns if "date" in c.lower()), None)

    if customer_col is None or channel_col not in df.columns:
        print("Required columns not found for LSTM.")
        return

    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.sort_values([customer_col, date_col])
    else:
        df = df.sort_values(customer_col)

    # Binary encode channel
    df[channel_col] = df[channel_col].map({"In-Store": 0, "Online": 1})
    df = df.dropna(subset=[channel_col])
    df[channel_col] = df[channel_col].astype(int)

    sequence_length = 4
    X_seq, y_seq = [], []

    for _, grp in df.groupby(customer_col):
        values = grp[channel_col].values
        if len(values) <= sequence_length:
            continue
        for i in range(len(values) - sequence_length):
            X_seq.append(values[i:i+sequence_length].reshape(sequence_length, 1))
            y_seq.append(values[i+sequence_length])

    if len(X_seq) < 50:
        print("Not enough sequences to train LSTM.")
        return

    X_seq = np.array(X_seq)
    y_seq = to_categorical(np.array(y_seq), num_classes=2)

    split = int(len(X_seq) * 0.8)
    X_train, X_test = X_seq[:split], X_seq[split:]
    y_train, y_test = y_seq[:split], y_seq[split:]

    model = Sequential([
        LSTM(32, input_shape=(sequence_length, 1)),
        Dense(2, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=1)

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print("LSTM Accuracy:", acc)

    with open(OUTPUT_DIR / "lstm_accuracy.txt", "w") as f:
        f.write(f"LSTM Accuracy: {acc:.4f}\n")


def main():
    print("Predictive Analytics Assignment Solution")
    print("Outputs will be saved to:", OUTPUT_DIR)
    run_random_forest()
    run_lstm()
    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()
