"""
Day 2: Rules-based transaction categorization.

Loads the raw transactions CSV from Day 1 and applies keyword-matching
rules to assign each transaction a category based on its description.
Anything that doesn't match a rule is labeled "Uncategorized" -- those
are the gaps Day 3's ML classifier will learn to fill.
"""

import pandas as pd
import re

INPUT_FILE = "data/transactions.csv"
OUTPUT_FILE = "data/transactions_rules_categorized.csv"

# Keyword -> Category mapping. Keys are matched case-insensitively
# against the transaction description. Order matters slightly for
# overlapping keywords, but in practice these are distinct enough.
CATEGORY_RULES = {
    "Salary": ["EMPLOYER", "PAYROLL", "DIRECT DEPOSIT", "SALARY"],
    "Rent": ["LANDLORD", "RENT PAYMENT", "PROPERTY MANAGEMENT"],
    "Utilities": ["ELECTRIC", "WATER COMPANY", "INTERNET SERVICE", "GAS COMPANY", "UTILITY"],
    "Groceries": ["WHOLE FOODS", "TRADER JOES", "SAFEWAY", "COSTCO", "GROCERY", "SUPERMARKET"],
    "Entertainment": ["NETFLIX", "SPOTIFY", "CINEMA", "STEAM", "HULU", "DISNEY+", "MOVIE"],
    "Dining": ["STARBUCKS", "CHIPOTLE", "PIZZA", "SUSHI", "TACO BELL", "RESTAURANT", "CAFE", "COFFEE"],
    "Fitness": ["GYM", "YOGA", "FITNESS"],
    "Shopping": ["TARGET", "AMAZON", "BEST BUY", "NIKE", "MALL", "RETAIL"],
    "Transport": ["UBER", "LYFT", "GAS STATION", "FUEL", "CAR INSURANCE", "PARKING"],
}


def categorize_by_rules(description: str, rules: dict) -> str:
    """
    Check a description against each category's keyword list.
    Returns the first matching category, or 'Uncategorized' if none match.
    """
    description_upper = description.upper()

    for category, keywords in rules.items():
        for keyword in keywords:
            if keyword in description_upper:
                return category

    return "Uncategorized"


def main():
    df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])

    print(f"Loaded {len(df)} transactions from {INPUT_FILE}")

    # Apply the rules-based categorizer to every row
    df["Category"] = df["Description"].apply(lambda desc: categorize_by_rules(desc, CATEGORY_RULES))

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved categorized data to {OUTPUT_FILE}")

    # Report how well the rules did
    category_counts = df["Category"].value_counts()
    print("\nCategory breakdown:")
    print(category_counts)

    uncategorized_count = category_counts.get("Uncategorized", 0)
    uncategorized_pct = (uncategorized_count / len(df)) * 100
    print(f"\n{uncategorized_count} transactions ({uncategorized_pct:.1f}%) could not be matched by rules.")

    if uncategorized_count > 0:
        print("\nSample uncategorized descriptions (these are what Day 3's ML layer will need to handle):")
        sample = df[df["Category"] == "Uncategorized"]["Description"].unique()[:10]
        for desc in sample:
            print(f"  - {desc}")


if __name__ == "__main__":
    main()