import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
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

X = df[features]
y = df["TX_FRAUD"]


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


# ============================================================
# MISSING VALUES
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
# FRAUD PROBABILITIES
# ============================================================

fraud_probability = model.predict_proba(X_test)[:, 1]


# ============================================================
# OVERALL MODEL QUALITY
# ============================================================

print("\n==============================")
print("MODEL RANKING PERFORMANCE")
print("==============================")

print(
    "ROC-AUC:",
    round(roc_auc_score(y_test, fraud_probability), 4)
)

print(
    "PR-AUC:",
    round(average_precision_score(y_test, fraud_probability), 4)
)


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]

print("\n==============================")
print("THRESHOLD ANALYSIS")
print("==============================")

print(
    "\nThreshold | Precision | Recall | F1 | False Positives | False Negatives"
)

for threshold in thresholds:

    y_pred = (fraud_probability >= threshold).astype(int)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred
    ).ravel()

    print(
        f"{threshold:9.2f} | "
        f"{precision:9.4f} | "
        f"{recall:6.4f} | "
        f"{f1:6.4f} | "
        f"{fp:15d} | "
        f"{fn:15d}"
    )


# ============================================================
# FIND BEST F1 THRESHOLD
# ============================================================

best_threshold = None
best_f1 = -1

for threshold in [i / 100 for i in range(5, 96)]:

    y_pred = (fraud_probability >= threshold).astype(int)

    score = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold


print("\n==============================")
print("BEST F1 THRESHOLD")
print("==============================")

print(
    "Threshold:",
    best_threshold
)

print(
    "F1:",
    round(best_f1, 4)
)


# ============================================================
# BEST THRESHOLD DETAILS
# ============================================================

y_best = (
    fraud_probability >= best_threshold
).astype(int)

best_precision = precision_score(
    y_test,
    y_best,
    zero_division=0
)

best_recall = recall_score(
    y_test,
    y_best,
    zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_best
).ravel()


print(
    "Precision:",
    round(best_precision, 4)
)

print(
    "Recall:",
    round(best_recall, 4)
)

print(
    "False Positives:",
    fp
)

print(
    "False Negatives:",
    fn
)

print(
    "True Positives:",
    tp
)

print(
    "True Negatives:",
    tn
)