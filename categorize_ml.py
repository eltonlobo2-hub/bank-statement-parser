"""
Day 3: ML-based categorization for transactions the rules engine missed.

Trains a TF-IDF + Logistic Regression text classifier on the transactions
that were successfully categorized by rules (Day 2), then uses that model
to predict categories for the "Uncategorized" transactions.

This mirrors how real systems bootstrap: rules handle clean, well-known
cases; a learned model picks up messy or novel ones.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

INPUT_FILE = "data/transactions_rules_categorized.csv"
OUTPUT_FILE = "data/transactions_final_categorized.csv"
MODEL_FILE = "data/category_classifier.joblib"
VECTORIZER_FILE = "data/tfidf_vectorizer.joblib"


def clean_description(desc: str) -> str:
    """Light text cleanup: uppercase, strip extra whitespace and reference numbers."""
    desc = desc.upper().strip()
    return desc


def train_classifier(df: pd.DataFrame):
    """
    Train a TF-IDF + Logistic Regression classifier on rows that already
    have a confident category label (i.e. everything rules could categorize).
    """
    labeled = df[df["Category"] != "Uncategorized"].copy()
    labeled["Description_Clean"] = labeled["Description"].apply(clean_description)

    X = labeled["Description_Clean"]
    y = labeled["Category"]

    # Hold out a test set so we can report a real accuracy number
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # TF-IDF on character n-grams works well for short, abbreviation-heavy
    # merchant strings (e.g. "SBUX" vs "STARBUCKS") better than word-level alone
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_vec, y_train)

    # Evaluate on the held-out test set
    y_pred = clf.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Trained on {len(X_train)} transactions, tested on {len(X_test)}")
    print(f"Test accuracy: {accuracy:.2%}\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return clf, vectorizer


def predict_uncategorized(df: pd.DataFrame, clf, vectorizer) -> pd.DataFrame:
    """Use the trained classifier to fill in categories for Uncategorized rows."""
    df = df.copy()
    uncategorized_mask = df["Category"] == "Uncategorized"

    if uncategorized_mask.sum() == 0:
        print("No uncategorized transactions to predict.")
        return df

    descriptions = df.loc[uncategorized_mask, "Description"].apply(clean_description)
    X_vec = vectorizer.transform(descriptions)

    predictions = clf.predict(X_vec)
    confidences = clf.predict_proba(X_vec).max(axis=1)

    df.loc[uncategorized_mask, "Category"] = predictions
    df.loc[uncategorized_mask, "Category_Source"] = "ML"
    df.loc[uncategorized_mask, "ML_Confidence"] = confidences

    # Mark the rule-based ones too, for transparency in the final dashboard
    df.loc[~uncategorized_mask, "Category_Source"] = "Rules"
    df.loc[~uncategorized_mask, "ML_Confidence"] = 1.0

    return df


def main():
    df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
    print(f"Loaded {len(df)} transactions\n")

    clf, vectorizer = train_classifier(df)

    final_df = predict_uncategorized(df, clf, vectorizer)

    final_df.to_csv(OUTPUT_FILE, index=False)
    joblib.dump(clf, MODEL_FILE)
    joblib.dump(vectorizer, VECTORIZER_FILE)

    print(f"\nSaved final categorized data to {OUTPUT_FILE}")
    print(f"Saved trained model to {MODEL_FILE}")

    # Show what the ML layer actually predicted for the previously uncategorized rows
    ml_predicted = final_df[final_df["Category_Source"] == "ML"]
    if len(ml_predicted) > 0:
        print(f"\nML layer categorized {len(ml_predicted)} previously uncategorized transactions:")
        print(ml_predicted[["Description", "Category", "ML_Confidence"]].to_string(index=False))

    print("\nFinal category breakdown (rules + ML combined):")
    print(final_df["Category"].value_counts())


if __name__ == "__main__":
    main()