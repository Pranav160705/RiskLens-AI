import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)


# ============================================================
# LOAD DATA
# ============================================================

DATA_PATH = "processed_data/features_april_1_7.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded")
print("Shape:", df.shape)


# ============================================================
# FEATURES
# ============================================================

features = [
    "TX_AMOUNT",
    "CUSTOMER_PREV_TX_COUNT",
    "PREVIOUS_AMOUNT",
    "CUSTOMER_PREV_AVG_AMOUNT",
    "AMOUNT_VS_CUSTOMER_AVG",
    "CUSTOMER_PREV_24H_TX",
    "HOUR",
    "DAY_OF_WEEK",
    "TX_DURING_NIGHT",
    "TERMINAL_PREV_TX_COUNT",
    "TERMINAL_PREV_FRAUD_COUNT",
    "TERMINAL_PREV_FRAUD_RATE"
]

target = "TX_FRAUD"

X = df[features]
y = df[target]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# HANDLE MISSING VALUES
# ============================================================

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)


# ============================================================
# RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest...")

model.fit(X_train, y_train)


# ============================================================
# PREDICTION
# ============================================================

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# ============================================================
# EVALUATION
# ============================================================

print("\n==============================")
print("RANDOM FOREST PERFORMANCE")
print("==============================")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        digits=4
    )
)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


print(
    "\nROC-AUC:",
    round(
        roc_auc_score(
            y_test,
            y_probability
        ),
        4
    )
)


print(
    "PR-AUC:",
    round(
        average_precision_score(
            y_test,
            y_probability
        ),
        4
    )
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\n==============================")
print("FEATURE IMPORTANCE")
print("==============================")

print(
    importance.to_string(index=False)
)