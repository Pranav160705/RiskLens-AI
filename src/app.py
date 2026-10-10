import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "processed_data",
    "features_april_1_7.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "risklens_model.pkl"
)

FEATURES = [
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

print("RiskLens AI")
print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)

model = None
imputer = None


def train_model():

    global model
    global imputer

    print("Training RiskLens model...")

    X = df[FEATURES]
    y = df["TX_FRAUD"]

    imputer = SimpleImputer(strategy="median")

    X_imputed = imputer.fit_transform(X)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_imputed, y)

    os.makedirs(
        os.path.dirname(MODEL_PATH),
        exist_ok=True
    )

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(
            {
                "model": model,
                "imputer": imputer
            },
            file
        )

    print("Model trained and saved.")


def load_model():

    global model
    global imputer

    if not os.path.exists(MODEL_PATH):

        train_model()
        return

    try:

        print("Loading existing RiskLens model...")

        with open(MODEL_PATH, "rb") as file:
            saved = pickle.load(file)

        model = saved["model"]
        imputer = saved["imputer"]

        print("Model loaded successfully.")

    except Exception:

        print("Existing model could not be loaded.")
        print("Training a fresh model...")

        train_model()


load_model()


def get_risk_level(score):

    if score >= 40:
        return "HIGH"

    if score >= 20:
        return "MEDIUM"

    return "LOW"


def generate_risk_reasons(data):

    reasons = []

    amount = float(data.get("TX_AMOUNT", 0) or 0)

    previous_amount = float(
        data.get("PREVIOUS_AMOUNT", 0) or 0
    )

    customer_average = float(
        data.get("CUSTOMER_PREV_AVG_AMOUNT", 0) or 0
    )

    amount_vs_average = float(
        data.get("AMOUNT_VS_CUSTOMER_AVG", 0) or 0
    )

    previous_24h = float(
        data.get("CUSTOMER_PREV_24H_TX", 0) or 0
    )

    terminal_fraud_count = float(
        data.get("TERMINAL_PREV_FRAUD_COUNT", 0) or 0
    )

    terminal_fraud_rate = float(
        data.get("TERMINAL_PREV_FRAUD_RATE", 0) or 0
    )

    night = int(
        float(
            data.get("TX_DURING_NIGHT", 0) or 0
        )
    )

    if amount_vs_average >= 2:

        reasons.append(
            "Transaction amount is significantly higher than normal"
        )

    elif (
        customer_average > 0
        and amount >= customer_average * 2
    ):

        reasons.append(
            "Transaction amount is significantly higher than the customer's average"
        )

    if previous_24h >= 6:

        reasons.append(
            "High transaction velocity detected in the previous 24 hours"
        )

    if (
        terminal_fraud_count >= 2
        or terminal_fraud_rate >= 0.10
    ):

        reasons.append(
            "Transaction terminal has significant previous fraud history"
        )

    if night == 1:

        reasons.append(
            "Transaction occurred during unusual night hours"
        )

    if (
        previous_amount > 0
        and amount >= previous_amount * 2
    ):

        reasons.append(
            "Current transaction is significantly larger than the customer's previous transaction"
        )

    if not reasons:

        reasons.append(
            "The model assigned a high risk score, but the current rule-based checks did not identify a specific risk indicator"
        )

    return reasons


def generate_investigation(
    risk_level,
    risk_score,
    reasons
):

    if risk_level == "HIGH":

        summary = (
            "This transaction shows multiple risk indicators. "
            "The transaction should be reviewed before approval."
        )

        action = "REVIEW TRANSACTION"

    elif risk_level == "MEDIUM":

        summary = (
            "This transaction shows some unusual behavioral indicators. "
            "Additional verification is recommended."
        )

        action = "VERIFY TRANSACTION"

    else:

        summary = (
            "This transaction does not show significant risk indicators "
            "based on the available transaction data."
        )

        action = "APPROVE / MONITOR"

    return summary, action


@app.route("/")
def home():

    return render_template("index.html")

@app.route("/dashboard")
def dashboard():

    return render_template("dashboard.html")
@app.route("/api")
def api_status():

    return jsonify({
        "system": "RiskLens AI",
        "status": "online",
        "message": "Fraud detection API is running"
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not data:

            return jsonify({
                "error": "No transaction data received"
            }), 400

        input_values = {}

        for feature in FEATURES:

            value = data.get(
                feature,
                np.nan
            )

            if value == "" or value is None:
                value = np.nan

            input_values[feature] = [float(value)]

        input_df = pd.DataFrame(input_values)

        input_imputed = imputer.transform(input_df)

        probability = model.predict_proba(
            input_imputed
        )[0][1]

        risk_score = float(probability * 100)

        risk_level = get_risk_level(risk_score)

        feature_data = pd.Series(input_imputed[0], index=FEATURES).to_dict()
        reasons = generate_risk_reasons(feature_data)

        investigation, action = generate_investigation(
            risk_level,
            risk_score,
            reasons
        )

        return jsonify({

            "system": "RiskLens AI",

            "model": "Random Forest",

            "risk_score": round(
                risk_score,
                2
            ),

            "risk_level": risk_level,

            "risk_reasons": reasons,

            "investigation_summary": investigation,

            "recommended_action": action

        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500





@app.route("/fraud-by-hour")
def fraud_by_hour():

    fraud_data = (
        df[df["TX_FRAUD"] == 1]
        .groupby("HOUR")
        .size()
        .reindex(
            range(24),
            fill_value=0
        )
    )

    return jsonify({

        "hours":
            list(range(24)),

        "fraud_counts":
            fraud_data.tolist()

    })


@app.route("/amount-analysis")
def amount_analysis():

    bins = [
        0,
        25,
        50,
        100,
        200,
        500,
        1000,
        float("inf")
    ]

    labels = [
        "0-25",
        "25-50",
        "50-100",
        "100-200",
        "200-500",
        "500-1000",
        "1000+"
    ]

    groups = pd.cut(
        df["TX_AMOUNT"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    counts = (
        groups
        .value_counts()
        .reindex(
            labels,
            fill_value=0
        )
    )

    return jsonify({

        "labels": labels,

        "counts":
            counts.tolist()

    })

@app.route("/stats", methods=["GET"])
def stats():

    try:
        data_path = os.path.join(BASE_DIR, "processed_data", "features_april_1_7.csv")

        stats_df = pd.read_csv(data_path)

        total_transactions = len(stats_df)

        fraud_transactions = int(stats_df["TX_FRAUD"].sum())

        legitimate_transactions = (
            total_transactions - fraud_transactions
        )

        fraud_rate = (
            (fraud_transactions / total_transactions) * 100
            if total_transactions > 0
            else 0
        )

        return jsonify({
            "total_transactions": total_transactions,
            "fraud_transactions": fraud_transactions,
            "legitimate_transactions": legitimate_transactions,
            "fraud_rate": round(fraud_rate, 4)
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


@app.route("/transactions")
def transactions():

    try:

        limit = request.args.get(
            "limit",
            default=20,
            type=int
        )

        if limit > 100:
            limit = 100

        transaction_columns = [
            "TRANSACTION_ID",
            "CUSTOMER_ID",
            "TX_AMOUNT",
            "TX_DATETIME",
            "TX_FRAUD"
        ]

        available_columns = [
            column
            for column in transaction_columns
            if column in df.columns
        ]

        transaction_data = (
            df[available_columns]
            .head(limit)
            .copy()
        )

        transaction_data = (
            transaction_data
            .replace({np.nan: None})
        )

        return jsonify(
            transaction_data.to_dict(
                orient="records"
            )
        )

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


@app.route("/batch-analysis", methods=["GET", "POST"])
def batch_analysis():
    if request.method == "GET":
        return render_template(
            "batch_analysis.html",
            analyzed=False,
            error=None,
            flagged_rows=[],
            total_count=0,
            flagged_count=0,
            flag_rate=0
        )

    uploaded_file = request.files.get("file")

    if not uploaded_file or not uploaded_file.filename:
        return render_template(
            "batch_analysis.html",
            analyzed=False,
            error="Please select a CSV file.",
            flagged_rows=[],
            total_count=0,
            flagged_count=0,
            flag_rate=0
        )

    if not uploaded_file.filename.lower().endswith(".csv"):
        return render_template(
            "batch_analysis.html",
            analyzed=False,
            error="Only .csv files are supported.",
            flagged_rows=[],
            total_count=0,
            flagged_count=0,
            flag_rate=0
        )

    try:
        batch = pd.read_csv(uploaded_file)

        if batch.empty:
            raise ValueError("The uploaded CSV contains no transactions.")

        missing = [column for column in FEATURES if column not in batch.columns]
        if missing:
            raise ValueError(
                "Missing required model features: " + ", ".join(missing)
            )

        if len(batch) > 100000:
            raise ValueError(
                "This first version supports up to 100,000 rows per upload."
            )

        # Use only the trained model's features. Never use TX_FRAUD as input.
        X_batch = batch[FEATURES].copy()

        for column in FEATURES:
            X_batch[column] = pd.to_numeric(
                X_batch[column], errors="coerce"
            )

        X_imputed = imputer.transform(X_batch)
        probabilities = model.predict_proba(X_imputed)

        fraud_class_index = list(model.classes_).index(1)
        scores = probabilities[:, fraud_class_index] * 100

        flagged_rows = []

        for position, score in enumerate(scores):
            risk_score = round(float(score), 2)
            risk_level = get_risk_level(risk_score)

            # This page lists only HIGH-risk transactions.
            if risk_level != "HIGH":
                continue

            row = batch.iloc[position]
            feature_data = pd.Series(
                X_imputed[position], index=FEATURES
            ).to_dict()
            reasons = generate_risk_reasons(feature_data)
            summary, action = generate_investigation(
                risk_level, risk_score, reasons
            )

            transaction_id = row.get("TRANSACTION_ID", position + 1)
            customer_id = row.get("CUSTOMER_ID", "N/A")
            amount = row.get("TX_AMOUNT", feature_data.get("TX_AMOUNT", 0))

            flagged_rows.append({
                "transaction_id": str(transaction_id),
                "customer_id": str(customer_id),
                "amount": round(float(amount), 2)
                    if pd.notna(amount) else 0,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "reasons": "; ".join(reasons),
                "action": action
            })

        total_count = len(batch)
        flagged_count = len(flagged_rows)
        flag_rate = round(flagged_count / total_count * 100, 2)

        return render_template(
            "batch_analysis.html",
            analyzed=True,
            error=None,
            flagged_rows=flagged_rows,
            total_count=total_count,
            flagged_count=flagged_count,
            flag_rate=flag_rate
        )

    except Exception as exc:
        return render_template(
            "batch_analysis.html",
            analyzed=False,
            error="Could not analyze this file: " + str(exc),
            flagged_rows=[],
            total_count=0,
            flagged_count=0,
            flag_rate=0
        )


if __name__ == "__main__":

    print()
    print("================================")
    print("RiskLens AI is running")
    print("================================")
    print("Open http://127.0.0.1:5000/")
    print("================================")
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
