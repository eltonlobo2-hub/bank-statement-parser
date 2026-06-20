# Bank Statement Parser & Analyzer

An intelligent transaction categorization and spending analysis system that uses rules-based keyword matching combined with machine learning to automatically categorize bank transactions, and flags unusual spending patterns in real time.

**Live demo:** [https://bank-statement-parser-xetgqiuyyezyjvhkwmzsoq.streamlit.app/]

## What it does

- **Synthetic transaction generation:** Creates realistic bank statement data spanning 4 months with recurring bills, salary deposits, groceries, dining, and random purchases.
- **Rules-based categorization:** Applies keyword-matching logic to categorize transactions into 9 spending categories (Salary, Rent, Utilities, Groceries, Dining, Entertainment, Fitness, Shopping, Transport). Catches ~98% of transactions.
- **ML-powered fallback:** Uses TF-IDF + Logistic Regression to categorize the messy, abbreviated, or unfamiliar merchant names the rules engine missed. Trained on successfully categorized transactions.
- **Spending anomaly detection:** Flags unusually large transactions within each category using z-score analysis (similar to financial fraud detection). A $500 Costco trip gets flagged if your typical grocery run is $90.
- **Interactive dashboard:** Streamlit app showing spending breakdown by category, daily spending trends, flagged anomalies with confidence scores, and a searchable transaction table.

## Why this project

Transaction categorization and anomaly detection are core features in fintech products (Mint, YNAB, expense management tools, fraud monitoring). This project demonstrates:

- **Full data pipeline:** from synthetic data generation through categorization to anomaly detection
- **Rules + ML hybrid approach:** Real systems don't use pure ML or pure rules; they layer them. Rules catch the straightforward cases fast and cheap, ML handles the edge cases.
- **Explainable AI:** Every flagged transaction shows its z-score and confidence level, not just a binary "anomaly" label
- **Production-thinking:** The model and vectorizer are serialized separately, so the dashboard can load them without retraining

## Tech stack

- **Python** for all data processing
- **pandas / numpy** for data manipulation and statistics
- **scikit-learn** (TF-IDF, Logistic Regression) for text classification
- **Streamlit** for the interactive dashboard
- **plotly** for charting

No paid APIs or subscriptions required anywhere.

## How it works

1. **`generate_data.py`** — Creates 500 realistic synthetic bank transactions with recurring bills, salary deposits, and random spending, including intentional "messiness" (abbreviated merchant names, reference numbers) to simulate real bank statements.

2. **`categorize_rules.py`** — Applies keyword-matching rules to categorize transactions. Handles ~98% of clean cases. Transactions that don't match any rule are labeled "Uncategorized."

3. **`categorize_ml.py`** — Trains a TF-IDF + Logistic Regression classifier on the successfully categorized transactions, then predicts categories for the "Uncategorized" ones. Saves the trained model and vectorizer as `.joblib` files so they can be reused without retraining.

4. **`detect_spending_anomalies.py`** — Computes mean and standard deviation of transaction amounts per category, then flags any transaction more than 2 standard deviations above the category mean as an anomaly.

5. **`dashboard.py`** — Streamlit dashboard loading all processed data and flagged transactions. Shows category breakdowns, spending trends, anomaly details, and a searchable transaction table.

## Running locally

```bash
git clone https://github.com/<your-username>/bank-statement-parser.git
cd bank-statement-parser
python -m venv venv
venv\Scripts\Activate.ps1        # on Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

python generate_data.py
python categorize_rules.py
python categorize_ml.py
python detect_spending_anomalies.py
streamlit run dashboard.py
```

The dashboard will open at `http://localhost:8501`.

## Key insights from the demo

- **Rules catch 98%:** The rules-based categorizer alone categorizes 490 of 500 transactions correctly, demonstrating that a simple keyword-matching baseline is surprisingly effective for the "easy" cases.
- **ML fills the gaps:** The remaining 10 transactions (abbreviated merchants like "SBUX STORE 0421" instead of "STARBUCKS COFFEE") are categorized by the ML layer, achieving 100% final accuracy on the demo dataset.
- **Anomalies are actionable:** 13 transactions (2.6% of spending) are flagged as unusual, mostly legitimate large purchases (bulk groceries, electronics) that stand out from typical daily spending.
- **Confidence scores matter:** Some ML predictions are lower-confidence (0.3–0.6) on truly ambiguous descriptions; in a real system, these would be sent to a human reviewer.

## Real-world extensions

- **Connect to a real bank API** (Plaid, Open Banking) instead of synthetic data
- **Add time-series patterns:** Flag not just large individual transactions but unusual spending *trends* (e.g., consistently overspending in a category over a month)
- **User feedback loop:** Let users correct miscategorizations so the model improves over time
- **Budget alerts:** Show users how much they've spent in each category vs. a budget threshold
- **Recurring transaction detection:** Automatically identify subscriptions and flag changes (e.g., a gym membership went from $50 to $100)

## Author

Elton Lobo  
[LinkedIn](https://www.linkedin.com/in/elton-lobo-236326214/) · eltonlobo2@gmail.com
