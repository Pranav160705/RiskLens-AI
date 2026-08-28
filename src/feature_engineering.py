import pandas as pd
from pathlib import Path


# ============================================================
# DATA LOCATION
# ============================================================

DATA_DIR = Path("simulated-data-raw/data")


# ============================================================
# LOAD DATA
# ============================================================

def load_data(start_day=1, end_day=7):
    """Load transaction files and combine them chronologically."""

    files = [
        DATA_DIR / f"2018-04-{day:02d}.pkl"
        for day in range(start_day, end_day + 1)
    ]

    dataframes = [
        pd.read_pickle(file)
        for file in files
    ]

    df = pd.concat(
        dataframes,
        ignore_index=True
    )

    # Sort chronologically so that historical
    # features only use information from the past.
    df = (
        df.sort_values("TX_DATETIME")
        .reset_index(drop=True)
    )

    return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_customer_features(df):
    """Create customer, time, terminal and velocity features."""

    # --------------------------------------------------------
    # CUSTOMER FEATURES
    # --------------------------------------------------------

    # Number of transactions made by this customer
    # BEFORE the current transaction.
    df["CUSTOMER_PREV_TX_COUNT"] = (
        df.groupby("CUSTOMER_ID").cumcount()
    )

    # Amount of customer's previous transaction.
    df["PREVIOUS_AMOUNT"] = (
        df.groupby("CUSTOMER_ID")["TX_AMOUNT"]
        .shift(1)
    )

    # Customer's historical average transaction amount.
    # Only previous transactions are considered.
    df["CUSTOMER_PREV_AVG_AMOUNT"] = (
        df.groupby("CUSTOMER_ID")["TX_AMOUNT"]
        .transform(
            lambda x: x.shift(1).expanding().mean()
        )
    )

    # Compare current amount with customer's
    # historical average amount.
    df["AMOUNT_VS_CUSTOMER_AVG"] = (
        df["TX_AMOUNT"]
        / (df["CUSTOMER_PREV_AVG_AMOUNT"] + 1e-6)
    )

    # --------------------------------------------------------
    # TIME FEATURES
    # --------------------------------------------------------

    # Hour of transaction.
    df["HOUR"] = (
        df["TX_DATETIME"].dt.hour
    )

    # Day of week.
    # Monday = 0
    # Sunday = 6
    df["DAY_OF_WEEK"] = (
        df["TX_DATETIME"].dt.dayofweek
    )

    # 1 = transaction during night
    # 0 = transaction during daytime
    df["TX_DURING_NIGHT"] = (
        (
            (df["HOUR"] < 6)
            | (df["HOUR"] >= 23)
        ).astype(int)
    )

    # --------------------------------------------------------
    # TERMINAL FEATURES
    # --------------------------------------------------------

    # Number of previous transactions at this terminal.
    df["TERMINAL_PREV_TX_COUNT"] = (
        df.groupby("TERMINAL_ID").cumcount()
    )

    # Number of previous fraudulent transactions
    # associated with this terminal.
    df["TERMINAL_PREV_FRAUD_COUNT"] = (
        df.groupby("TERMINAL_ID")["TX_FRAUD"]
        .transform(
            lambda x:
            x.shift(1)
            .fillna(0)
            .cumsum()
        )
    )

    # Historical fraud rate of the terminal.
    df["TERMINAL_PREV_FRAUD_RATE"] = (
        df["TERMINAL_PREV_FRAUD_COUNT"]
        / (df["TERMINAL_PREV_TX_COUNT"] + 1)
    )

    # --------------------------------------------------------
    # CUSTOMER 24-HOUR VELOCITY
    # --------------------------------------------------------

    # Number of transactions made by this customer
    # during the previous 24 hours.
    #
    # closed="left" means the current transaction
    # is NOT included in the count.

    df["CUSTOMER_PREV_24H_TX"] = (
        df.groupby(
            "CUSTOMER_ID",
            group_keys=False
        )
        .apply(
            lambda x: x.rolling(
                "24h",
                on="TX_DATETIME",
                closed="left"
            )["TRANSACTION_ID"].count(),
            include_groups=False
        )
        .reset_index(level=0, drop=True)
        .to_numpy()
    )

    # No previous transactions = 0.
    df["CUSTOMER_PREV_24H_TX"] = (
        df["CUSTOMER_PREV_24H_TX"]
        .fillna(0)
    )

    return df


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    df = load_data()

    # --------------------------------------------------------
    # CREATE FEATURES
    # --------------------------------------------------------

    df = create_customer_features(df)

    # --------------------------------------------------------
    # DISPLAY DATASET INFORMATION
    # --------------------------------------------------------

    print("Dataset shape:", df.shape)

    print("\nDate range:")

    print(
        df["TX_DATETIME"].min(),
        "to",
        df["TX_DATETIME"].max()
    )

    # --------------------------------------------------------
    # FEATURE LIST
    # --------------------------------------------------------

    feature_columns = [

        # Customer features
        "CUSTOMER_PREV_TX_COUNT",
        "PREVIOUS_AMOUNT",
        "CUSTOMER_PREV_AVG_AMOUNT",
        "AMOUNT_VS_CUSTOMER_AVG",
        "CUSTOMER_PREV_24H_TX",

        # Time features
        "HOUR",
        "DAY_OF_WEEK",
        "TX_DURING_NIGHT",

        # Terminal features
        "TERMINAL_PREV_TX_COUNT",
        "TERMINAL_PREV_FRAUD_COUNT",
        "TERMINAL_PREV_FRAUD_RATE"
    ]

    print("\nFeature columns:")

    print(feature_columns)

    # --------------------------------------------------------
    # SAMPLE
    # --------------------------------------------------------

    print("\nSample:")

    print(
        df[
            feature_columns + ["TX_FRAUD"]
        ]
        .head(10)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # SAVE PROCESSED DATASET
    # --------------------------------------------------------

    output_path = Path(
        "processed_data/features_april_1_7.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nFeature dataset saved to:")

    print(output_path)