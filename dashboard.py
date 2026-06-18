"""
Day 5: Interactive Streamlit dashboard for bank statement analysis.

Visualizes categorized spending, anomalies, and trends.
Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

DATA_FILE = "data/transactions_with_anomalies.csv"


@st.cache_data
def load_data():
    """Load and parse the final transaction data."""
    df = pd.read_csv(DATA_FILE, parse_dates=["Date"])
    return df


def filter_by_date_range(df: pd.DataFrame, start_date, end_date):
    """Filter transactions to a date range."""
    return df[(df["Date"] >= start_date) & (df["Date"] <= end_date)]


def plot_spending_by_category(df: pd.DataFrame):
    """Pie chart of total spending by category."""
    spending = df[df["Type"] == "withdrawal"]
    category_totals = spending.groupby("Category")["Amount"].sum().sort_values(ascending=False)

    fig = go.Figure(data=[go.Pie(labels=category_totals.index, values=category_totals.values)])
    fig.update_layout(title="Spending Distribution by Category", height=400)
    return fig


def plot_spending_trend(df: pd.DataFrame):
    """Time series of cumulative spending over time."""
    spending = df[df["Type"] == "withdrawal"].sort_values("Date").copy()
    spending["Cumulative_Spend"] = spending["Amount"].cumsum()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=spending["Date"],
            y=spending["Cumulative_Spend"],
            mode="lines",
            name="Cumulative Spending",
            line=dict(color="steelblue", width=2),
        )
    )
    fig.update_layout(
        title="Cumulative Spending Over Time",
        xaxis_title="Date",
        yaxis_title="Cumulative Amount ($)",
        height=350,
    )
    return fig


def plot_category_breakdown(df: pd.DataFrame):
    """Bar chart of spending by category."""
    spending = df[df["Type"] == "withdrawal"]
    category_totals = spending.groupby("Category")["Amount"].sum().sort_values(ascending=False)

    fig = go.Figure(data=[go.Bar(x=category_totals.index, y=category_totals.values, marker_color="steelblue")])
    fig.update_layout(
        title="Total Spending by Category",
        xaxis_title="Category",
        yaxis_title="Total Amount ($)",
        height=350,
    )
    return fig


def display_key_metrics(df: pd.DataFrame):
    """Show summary statistics."""
    spending = df[df["Type"] == "withdrawal"]
    income = df[df["Type"] == "deposit"]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Spent", f"${spending['Amount'].sum():.2f}")

    with col2:
        st.metric("Total Income", f"${income['Amount'].sum():.2f}")

    with col3:
        st.metric("Avg Transaction", f"${spending['Amount'].mean():.2f}")

    with col4:
        st.metric("Num Transactions", len(df))


def display_anomalies_table(df: pd.DataFrame):
    """Show flagged anomalous transactions."""
    anomalies = df[df["Is_Spending_Anomaly"]].sort_values("Spend_Z_Score", ascending=False)

    if len(anomalies) == 0:
        st.info("No unusual spending flagged.")
        return

    st.subheader(f"🚨 Flagged Anomalies ({len(anomalies)} transactions)")

    display_cols = ["Date", "Description", "Category", "Amount", "Category_Mean", "Spend_Z_Score"]
    anomalies_display = anomalies[display_cols].copy()
    anomalies_display["Amount"] = anomalies_display["Amount"].apply(lambda x: f"${x:.2f}")
    anomalies_display["Category_Mean"] = anomalies_display["Category_Mean"].apply(lambda x: f"${x:.2f}")
    anomalies_display["Spend_Z_Score"] = anomalies_display["Spend_Z_Score"].apply(lambda x: f"{x:.2f}σ")

    st.dataframe(anomalies_display, use_container_width=True, hide_index=True)


def display_transactions_table(df: pd.DataFrame):
    """Show all transactions in the filtered range."""
    st.subheader("All Transactions")

    display_cols = ["Date", "Description", "Category", "Amount", "Type", "Category_Source"]
    trans_display = df[display_cols].copy()
    trans_display["Amount"] = trans_display["Amount"].apply(lambda x: f"${x:.2f}")

    st.dataframe(trans_display, use_container_width=True, hide_index=True)


def main():
    st.set_page_config(page_title="Bank Statement Analyzer", layout="wide")
    st.title("💰 Bank Statement Analyzer")
    st.caption("Categorizes spending, detects anomalies, and surfaces insights using rules + ML.")

    df = load_data()

    # Date range selector
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=df["Date"].min())
    with col2:
        end_date = st.date_input("End Date", value=df["Date"].max())

    # Filter data
    filtered_df = filter_by_date_range(df, pd.Timestamp(start_date), pd.Timestamp(end_date))

    if len(filtered_df) == 0:
        st.warning("No transactions in the selected date range.")
        return

    # Key metrics
    display_key_metrics(filtered_df)

    st.divider()

    # Charts
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_spending_by_category(filtered_df), use_container_width=True)
    with col2:
        st.plotly_chart(plot_category_breakdown(filtered_df), use_container_width=True)

    st.plotly_chart(plot_spending_trend(filtered_df), use_container_width=True)

    st.divider()

    # Anomalies
    display_anomalies_table(filtered_df)

    st.divider()

    # All transactions
    if st.checkbox("Show all transactions"):
        display_transactions_table(filtered_df)

    st.divider()

    st.subheader("How this works")
    st.markdown(
        """
    **Categorization:**
    - Rules engine matches merchant descriptions to known categories (e.g., "NETFLIX" → Entertainment)
    - ML classifier (TF-IDF + Logistic Regression) fills in gaps for messy/unfamiliar descriptions
    - Category_Source column shows which system assigned each category

    **Anomaly Detection:**
    - For each category, we compute the typical transaction amount (mean) and variability (std dev)
    - Transactions more than 2 standard deviations above the mean are flagged as unusual
    - Spend_Z_Score shows how many standard deviations above normal this transaction is
    """
    )


if __name__ == "__main__":
    main()