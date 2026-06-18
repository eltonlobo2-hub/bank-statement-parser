"""
Day 4: Spending anomaly detection.

For each category, computes the mean and standard deviation of transaction
amounts, then flags any transaction whose amount is unusually large relative
to its category's typical range (z-score based, same statistical approach
as the stock anomaly project, applied here to spending behavior instead).
"""

import pandas as pd

INPUT_FILE = "data/transactions_final_categorized.csv"
OUTPUT_FILE = "data/transactions_with_anomalies.csv"
Z_SCORE_THRESHOLD = 2.0


def compute_category_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean and std dev of transaction amount per category.
    Only considers withdrawals (spending), not deposits like salary.
    """
    spending = df[df["Type"] == "withdrawal"]
    stats = spending.groupby("Category")["Amount"].agg(["mean", "std"]).reset_index()
    stats.columns = ["Category", "Category_Mean", "Category_Std"]
    return stats


def flag_anomalies(df: pd.DataFrame, stats: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Merge category stats onto each transaction and compute a z-score and flag."""
    df = df.merge(stats, on="Category", how="left")

    # Avoid division by zero for categories with only one transaction (std = NaN or 0)
    zero_or_nan_std = df["Category_Std"].isna() | (df["Category_Std"] == 0)
    df.loc[zero_or_nan_std, "Category_Std"] = df.loc[zero_or_nan_std, "Category_Mean"] * 0.1

    df["Spend_Z_Score"] = (df["Amount"] - df["Category_Mean"]) / df["Category_Std"]

    # Only flag withdrawals (spending), and only flag unusually HIGH amounts
    # (we care about overspending, not unusually small/cheap transactions)
    df["Is_Spending_Anomaly"] = (df["Type"] == "withdrawal") & (df["Spend_Z_Score"] > threshold)

    return df


def summarize_anomalies(df: pd.DataFrame):
    """Print a business-analyst-style narrative summary of flagged transactions."""
    anomalies = df[df["Is_Spending_Anomaly"]].sort_values("Spend_Z_Score", ascending=False)
    count = len(anomalies)

    print(f"\n{count} unusual spending transaction(s) flagged out of {len(df[df['Type'] == 'withdrawal'])} total withdrawals.")

    if count == 0:
        return

    print("\nTop flagged transactions (largest deviation from category norm first):")
    display_cols = ["Date", "Description", "Category", "Amount", "Category_Mean", "Spend_Z_Score"]
    print(anomalies[display_cols].head(10).to_string(index=False))

    print("\nFlags by category:")
    print(anomalies["Category"].value_counts())


def main():
    df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
    print(f"Loaded {len(df)} transactions")

    stats = compute_category_stats(df)
    print("\nCategory spending baselines:")
    print(stats.round(2))

    df = flag_anomalies(df, stats, Z_SCORE_THRESHOLD)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved to {OUTPUT_FILE}")

    summarize_anomalies(df)


if __name__ == "__main__":
    main()