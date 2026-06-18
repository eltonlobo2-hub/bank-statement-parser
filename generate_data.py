"""
Day 1: Generate synthetic bank transaction data.

Creates a CSV of realistic bank transactions spanning ~4 months with:
- Monthly recurring bills (rent, utilities, subscriptions)
- Bi-weekly salary deposits
- Frequent grocery/food spending
- Occasional large purchases
- Random small transactions

This serves as our training/demo dataset for the categorization engine.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Configuration
OUTPUT_FILE = "data/transactions.csv"
START_DATE = datetime(2026, 2, 1)
END_DATE = datetime(2026, 5, 31)
NUM_TRANSACTIONS = 500

# Transaction templates organized by category
TRANSACTIONS = {
    "Salary": [
        {"desc": "EMPLOYER DIRECT DEPOSIT", "amount_range": (3500, 4500), "frequency": "bi-weekly"},
    ],
    "Rent": [
        {"desc": "LANDLORD PAYMENT", "amount_range": (1200, 1200), "frequency": "monthly"},
    ],
    "Utilities": [
        {"desc": "ELECTRIC COMPANY PAYMENT", "amount_range": (80, 150), "frequency": "monthly"},
        {"desc": "WATER COMPANY BILL", "amount_range": (30, 60), "frequency": "monthly"},
        {"desc": "INTERNET SERVICE PROVIDER", "amount_range": (50, 80), "frequency": "monthly"},
    ],
    "Groceries": [
        {"desc": "WHOLE FOODS MARKET", "amount_range": (20, 120), "frequency": "regular"},
        {"desc": "TRADER JOES", "amount_range": (30, 100), "frequency": "regular"},
        {"desc": "SAFEWAY GROCERY", "amount_range": (25, 110), "frequency": "regular"},
        {"desc": "COSTCO WAREHOUSE", "amount_range": (60, 200), "frequency": "regular"},
    ],
    "Entertainment": [
        {"desc": "NETFLIX SUBSCRIPTION", "amount_range": (15, 15), "frequency": "monthly"},
        {"desc": "SPOTIFY PREMIUM", "amount_range": (10, 10), "frequency": "monthly"},
        {"desc": "CINEMA TICKETS", "amount_range": (30, 50), "frequency": "occasional"},
        {"desc": "STEAM GAMES PURCHASE", "amount_range": (10, 60), "frequency": "occasional"},
    ],
    "Dining": [
        {"desc": "STARBUCKS COFFEE", "amount_range": (5, 12), "frequency": "regular"},
        {"desc": "CHIPOTLE MEXICAN", "amount_range": (12, 18), "frequency": "regular"},
        {"desc": "PIZZA HUT DELIVERY", "amount_range": (20, 35), "frequency": "regular"},
        {"desc": "SUSHI RESTAURANT", "amount_range": (15, 40), "frequency": "occasional"},
        {"desc": "TACO BELL", "amount_range": (8, 15), "frequency": "regular"},
    ],
    "Fitness": [
        {"desc": "GYM MEMBERSHIP", "amount_range": (50, 50), "frequency": "monthly"},
        {"desc": "YOGA STUDIO PAYMENT", "amount_range": (15, 15), "frequency": "monthly"},
    ],
    "Shopping": [
        {"desc": "TARGET STORE", "amount_range": (20, 100), "frequency": "occasional"},
        {"desc": "AMAZON PURCHASE", "amount_range": (15, 150), "frequency": "occasional"},
        {"desc": "BEST BUY ELECTRONICS", "amount_range": (40, 300), "frequency": "occasional"},
        {"desc": "NIKE STORE", "amount_range": (50, 200), "frequency": "occasional"},
    ],
    "Transport": [
        {"desc": "UBER RIDE", "amount_range": (8, 25), "frequency": "occasional"},
        {"desc": "GAS STATION FUEL", "amount_range": (40, 80), "frequency": "regular"},
        {"desc": "CAR INSURANCE PAYMENT", "amount_range": (120, 120), "frequency": "monthly"},
    ],
}


def generate_transactions(start_date, end_date, target_count):
    """Generate a list of transactions with realistic patterns."""
    transactions = []
    
    # Pre-generate recurring transaction dates
    salary_dates = []
    rent_dates = []
    utility_dates = []
    subscription_dates = []
    
    # Bi-weekly salary on the 6th and 20th of each month
    d = start_date
    while d <= end_date:
        if d.day in [6, 20]:
            salary_dates.append(d)
        d += timedelta(days=1)
    
    # Monthly bills on the 1st
    d = start_date.replace(day=1)
    while d <= end_date:
        rent_dates.append(d)
        # Utilities spread across the month
        utility_dates.extend([d + timedelta(days=x) for x in [5, 10, 15]])
        # Subscriptions
        subscription_dates.extend([d + timedelta(days=x) for x in [3, 7, 12]])
        # Move to next month
        if d.month == 12:
            d = d.replace(year=d.year + 1, month=1)
        else:
            d = d.replace(month=d.month + 1)
    
    # Add all recurring transactions
    for date in salary_dates:
        amount = np.random.uniform(3500, 4500)
        transactions.append({
            "Date": date.strftime("%Y-%m-%d"),
            "Description": "EMPLOYER DIRECT DEPOSIT",
            "Amount": round(amount, 2),
            "Type": "deposit",
            "Category": "Salary"
        })
    
    for date in rent_dates:
        transactions.append({
            "Date": date.strftime("%Y-%m-%d"),
            "Description": "LANDLORD PAYMENT",
            "Amount": 1200.0,
            "Type": "withdrawal",
            "Category": "Rent"
        })
    
    for date in utility_dates:
        if date <= end_date:
            amount = np.random.uniform(80, 150)
            desc = np.random.choice(["ELECTRIC COMPANY PAYMENT", "WATER COMPANY BILL", "INTERNET SERVICE PROVIDER"])
            transactions.append({
                "Date": date.strftime("%Y-%m-%d"),
                "Description": desc,
                "Amount": round(amount, 2),
                "Type": "withdrawal",
                "Category": "Utilities"
            })
    
    for date in subscription_dates:
        if date <= end_date:
            amount = np.random.uniform(10, 15)
            desc = np.random.choice(["NETFLIX SUBSCRIPTION", "SPOTIFY PREMIUM"])
            transactions.append({
                "Date": date.strftime("%Y-%m-%d"),
                "Description": desc,
                "Amount": round(amount, 2),
                "Type": "withdrawal",
                "Category": "Entertainment"
            })
    
    # Add random regular transactions to reach target count
    remaining = target_count - len(transactions)
    d = start_date
    days_span = (end_date - start_date).days
    
    while remaining > 0:
        # Spread transactions evenly across the date range
        random_days = np.random.randint(0, days_span)
        date = start_date + timedelta(days=random_days)
        
        # Weighted random category selection
        category = np.random.choice(
            ["Groceries", "Dining", "Shopping", "Transport"],
            p=[0.40, 0.30, 0.20, 0.10]
        )
        
        category_options = TRANSACTIONS[category]
        trans_template = np.random.choice(category_options)
        
        amount = np.random.uniform(trans_template["amount_range"][0], trans_template["amount_range"][1])
        
        # Occasionally add a large purchase (unusual spending, ~5% chance)
        if np.random.random() < 0.05:
            amount *= np.random.uniform(2, 4)
        
        transactions.append({
            "Date": date.strftime("%Y-%m-%d"),
            "Description": trans_template["desc"],
            "Amount": round(amount, 2),
            "Type": "withdrawal",
            "Category": category
        })
        
        remaining -= 1
    
    return transactions


def main():
    import os
    os.makedirs("data", exist_ok=True)
    
    print("Generating synthetic bank transactions...")
    transactions = generate_transactions(START_DATE, END_DATE, NUM_TRANSACTIONS)
    
    # Convert to DataFrame and sort by date
    df = pd.DataFrame(transactions)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    
    # Inject realistic messiness: abbreviations, reference numbers, slight variations
    # This simulates how real bank statements format merchant names inconsistently
    messy_variants = {
        "WHOLE FOODS MARKET": ["WHOLEFDS #4521", "WHOLE FDS MKT 4521", "WFM SUPERMARKET"],
        "TRADER JOES": ["TRADER JOE S #112", "TJ GROCERY 112"],
        "STARBUCKS COFFEE": ["SBUX STORE 0421", "STARBUCKS #0421 SEATTLE"],
        "CHIPOTLE MEXICAN": ["CHIPOTLE ONLINE ORDER", "CMG*CHIPOTLE 2291"],
        "UBER RIDE": ["UBER *TRIP HELP.UBER.COM", "UBER EATS"],
        "AMAZON PURCHASE": ["AMZN MKTP US*A1B2C3", "AMAZON.COM*A4D5E6"],
        "GAS STATION FUEL": ["SHELL OIL 57492810", "CHEVRON 0039182"],
        "TARGET STORE": ["TARGET 00012345", "TARGET T-1234"],
    }

    sample_idx = df.sample(frac=0.15, random_state=42).index
    for idx in sample_idx:
        desc = df.loc[idx, "Description"]
        if desc in messy_variants:
            df.loc[idx, "Description"] = np.random.choice(messy_variants[desc])
    # Save to CSV (without the Category column, we'll predict that in later days)
    df_to_save = df[["Date", "Description", "Amount", "Type"]].copy()
    df_to_save.to_csv(OUTPUT_FILE, index=False)
    
    print(f"✓ Generated {len(df)} transactions")
    print(f"✓ Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"✓ Saved to {OUTPUT_FILE}")
    print(f"\nSample transactions:")
    print(df[["Date", "Description", "Amount", "Category"]].head(10))
    print(f"\nCategory distribution:")
    print(df["Category"].value_counts())


if __name__ == "__main__":
    main()