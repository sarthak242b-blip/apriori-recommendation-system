# Apriori Recommendation System 🛒

A Python project for **market basket analysis** and product recommendations using Apriori. It discovers frequent itemsets, generates association rules and calculates **support, confidence and lift**. Includes **K-Means customer segmentation**, interactive visualizations and a Streamlit dashboard.

> **Data disclosure:** The included dataset is synthetic (12 transactions). The sample outputs do not validate claims about larger real-world datasets.

## Features

- Apriori frequent itemset mining with adjustable thresholds
- Product recommendations based on previously purchased items
- Association rules scored by support, confidence and lift
- Customer segmentation with K-Means based on spending, purchase frequency and product variety
- Interactive Plotly lift heatmap and NetworkX product-relationship graph
- Streamlit dashboard with CSV upload and export
- Unit tests and GitHub Actions CI

## Getting started

```bash
git clone https://github.com/sarthak242b-blip/apriori-recommendation-system.git
cd apriori-recommendation-system
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python apriori_recommendation_system.py
```

Launch interactive dashboard:

```bash
streamlit run app.py
```

Test the project:

```bash
pip install pytest
pytest -q
```

Run your own CSV:

```bash
python apriori_recommendation_system.py --csv your_transactions.csv --min-support 0.18 --min-confidence 0.62
```

## Expected CSV columns

| Column | Required | Purpose |
|---|---|---|
| transaction_id | Yes | Unique order identifier |
| item | Yes | Item name |
| customer_id | No | Customer ID (defaults to transaction ID) |
| quantity | No | Nonnegative quantity (default 1) |
| price | No | Nonnegative unit price (default 1.0) |

Each row corresponds to an item purchased in a transaction. See `data/transactions.csv`.

## Results

The command-line tool writes `outputs/frequent_itemsets.csv`, `outputs/association_rules.csv`, `outputs/customer_segments.csv` and interactive HTML plots. This directory is ignored by Git because it can be generated again.

**Support:** P(A ∪ B) · **Confidence:** P(B | A) · **Lift:** P(B | A)/P(B). Lift above 1 suggests a positive association, not causality.

## Project structure

```text
apriori_recommendation_system.py  # Apriori, recommendations, segmentation, CLI
app.py                           # Streamlit dashboard
data/transactions.csv            # Synthetic test data
tests/test_apriori.py            # Automated tests
.github/workflows/tests.yml      # GitHub Actions CI
requirements.txt                 # Dependencies
```

## Limitations

- The example dataset is small, synthetic and not evidence of large-scale commercial results.
- Item names should be normalized; exported itemsets use commas as separators.
- Python candidate-based Apriori is intended for educational or moderately sized datasets.
- K-Means segments are descriptive, not ground-truth customer categories.

**Author:** Sarthak Biswas · IIT Kharagpur
