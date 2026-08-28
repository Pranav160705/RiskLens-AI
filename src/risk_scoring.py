import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "processed_data",
    "features_april_1_7.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "risklens_model.pkl"
)

IMPUTER_PATH = os.path.join(
    MODEL_DIR,
    "risklens_imputer.pkl"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "processed_data",
    "risk_scored_transactions.csv"
)


# Create models folder if it doesn't exist
os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

print("Dataset loaded")
print("Shape:", df.shape)


# ============================================================
# 3. SELECT FEATURES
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
# 4. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save original test indices
# before converting X_test into NumPy array.

X_test_indices = X_test.index


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 5. HANDLE MISSING VALUES
# ============================================================

imputer = SimpleImputer(
    strategy="median"
)

X_train = imputer.fit_transform(
    X_train
)

X_test = imputer.transform(
    X_test
)


# ============================================================
# 6. TRAIN RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

print("\nTraining RiskLens model...")

model.fit(
    X_train,
    y_train
)


# ============================================================
# 7. SAVE MODEL + IMPUTER
# ============================================================

joblib.dump(
    model,
    MODEL_PATH
)

joblib.dump(
    imputer,
    IMPUTER_PATH
)

print("\n==============================")
print("MODEL SAVED")
print("==============================")

print("Model:")
print(MODEL_PATH)

print("\nImputer:")
print(IMPUTER_PATH)


# ============================================================
# 8. PREDICT FRAUD RISK
# ============================================================

risk_probability = model.predict_proba(
    X_test
)[:, 1]


# Convert probability to 0-100 Risk Score

risk_score = risk_probability * 100


# ============================================================
# 9. ASSIGN RISK LEVEL
# ============================================================

def get_risk_level(score):

    if score >= 40:
        return "HIGH"

    elif score >= 20:
        return "MEDIUM"

    else:
        return "LOW"


risk_level = [
    get_risk_level(score)
    for score in risk_score
]


# ============================================================
# 10. CREATE RESULTS DATAFRAME
# ============================================================

results = df.loc[
    X_test_indices
].copy()

results["RISK_SCORE"] = risk_score

results["RISK_LEVEL"] = risk_level


# ============================================================
# 11. SORT BY RISK
# ============================================================

results = results.sort_values(
    "RISK_SCORE",
    ascending=False
)


# ============================================================
# 12. DISPLAY TOP HIGH-RISK TRANSACTIONS
# ============================================================

print("\n==============================")
print("RISKLENS AI RESULTS")
print("==============================")


display_columns = [
    "TRANSACTION_ID",
    "CUSTOMER_ID",
    "TX_AMOUNT",
    "TX_DATETIME",
    "RISK_SCORE",
    "RISK_LEVEL",
    "TX_FRAUD"
]


print(
    results[
        display_columns
    ].head(20).to_string(
        index=False
    )
)


# ============================================================
# 13. RISK DISTRIBUTION
# ============================================================

print("\n==============================")
print("RISK DISTRIBUTION")
print("==============================")


print(
    results["RISK_LEVEL"].value_counts()
)


# ============================================================
# 14. SAVE RISK-SCORED DATASET
# ============================================================

results.to_csv(
    OUTPUT_PATH,
    index=False
)


print("\nRisk-scored dataset saved to:")

print(OUTPUT_PATH)