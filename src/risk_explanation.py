import pandas as pd


# ============================================================
# LOAD RISK-SCORED DATA
# ============================================================

DATA_PATH = "processed_data/risk_scored_transactions.csv"

df = pd.read_csv(DATA_PATH)

print("Risk-scored dataset loaded")
print("Shape:", df.shape)


# ============================================================
# EXPLANATION FUNCTION
# ============================================================

def generate_explanations(row):

    reasons = []


    # --------------------------------------------------------
    # 1. Unusual transaction amount
    # --------------------------------------------------------

    amount_ratio = row["AMOUNT_VS_CUSTOMER_AVG"]

    if pd.notna(amount_ratio):

        if amount_ratio >= 5:
            reasons.append(
                "Transaction amount is more than 5x the customer's average"
            )

        elif amount_ratio >= 3:
            reasons.append(
                "Transaction amount is significantly higher than the customer's average"
            )

        elif amount_ratio >= 2:
            reasons.append(
                "Transaction amount is higher than the customer's normal spending"
            )


    # --------------------------------------------------------
    # 2. High transaction velocity
    # --------------------------------------------------------

    previous_24h = row["CUSTOMER_PREV_24H_TX"]

    if previous_24h >= 8:

        reasons.append(
            "High transaction velocity detected in the previous 24 hours"
        )

    elif previous_24h >= 5:

        reasons.append(
            "Elevated transaction activity detected in the previous 24 hours"
        )


    # --------------------------------------------------------
    # 3. Terminal fraud history
    # --------------------------------------------------------

    terminal_fraud_rate = row["TERMINAL_PREV_FRAUD_RATE"]

    if terminal_fraud_rate >= 0.10:

        reasons.append(
            "Transaction terminal has a significant previous fraud history"
        )

    elif terminal_fraud_rate > 0:

        reasons.append(
            "Transaction terminal has previous fraud activity"
        )


    # --------------------------------------------------------
    # 4. Terminal transaction activity
    # --------------------------------------------------------

    terminal_transactions = row["TERMINAL_PREV_TX_COUNT"]

    if terminal_transactions >= 20:

        reasons.append(
            "Terminal has a high historical transaction volume"
        )


    # --------------------------------------------------------
    # 5. Night transaction
    # --------------------------------------------------------

    if row["TX_DURING_NIGHT"] == 1:

        reasons.append(
            "Transaction occurred during the defined night period"
        )


    # --------------------------------------------------------
    # 6. Customer transaction history
    # --------------------------------------------------------

    previous_transactions = row["CUSTOMER_PREV_TX_COUNT"]

    if previous_transactions == 0:

        reasons.append(
            "No previous transaction history available for this customer"
        )


    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    if len(reasons) == 0:

        reasons.append(
            "Transaction behavior differs from patterns learned by the model"
        )


    return reasons


# ============================================================
# GENERATE EXPLANATIONS
# ============================================================

df["RISK_REASONS"] = df.apply(
    generate_explanations,
    axis=1
)


# ============================================================
# DISPLAY HIGH-RISK TRANSACTIONS
# ============================================================

print("\n==============================")
print("RISKLENS AI EXPLANATIONS")
print("==============================")


high_risk = df[
    df["RISK_LEVEL"] == "HIGH"
].copy()


for _, row in high_risk.head(10).iterrows():

    print("\n--------------------------------")
    print("Transaction:", row["TRANSACTION_ID"])
    print("Customer:", row["CUSTOMER_ID"])
    print("Amount:", row["TX_AMOUNT"])
    print("Risk Score:", round(row["RISK_SCORE"], 2))
    print("Risk Level:", row["RISK_LEVEL"])
    print("Actual Fraud Label:", row["TX_FRAUD"])

    print("\nRisk Reasons:")

    for reason in row["RISK_REASONS"]:
        print(" -", reason)


# ============================================================
# SAVE
# ============================================================

OUTPUT_PATH = "processed_data/risk_explained_transactions.csv"

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n==============================")
print("EXPLANATION DATASET SAVED")
print("==============================")

print(OUTPUT_PATH)