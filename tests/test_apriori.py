from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apriori_recommendation_system import (
    load_transactions, create_basket, mine_itemsets_and_rules,
    recommend_items, customer_segmentation,
)

SAMPLE = Path(__file__).resolve().parents[1] / "data/transactions.csv"

def test_pipeline():
    tx = load_transactions(SAMPLE)
    basket = create_basket(tx)
    freq, rules = mine_itemsets_and_rules(basket, .18, .62)
    assert len(basket) == 12
    assert len(freq) > 0
    assert not rules.empty
    assert (rules["confidence"] >= .62).all()
    assert all(0 < x <= 1 for x in freq["support"])
    assert "Laptop" not in set(recommend_items(rules, ["Laptop", "Mouse"]).get("item", []))
    assert len(customer_segmentation(tx)) == 12

def test_bad_threshold():
    with pytest.raises(ValueError):
        mine_itemsets_and_rules(create_basket(load_transactions(SAMPLE)), 0)

def test_missing_required_column(tmp_path):
    csv = tmp_path / "bad.csv"
    pd.DataFrame({"item": ["Mouse"]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="transaction_id"):
        load_transactions(csv)

def test_empty_recommendations():
    empty = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    assert recommend_items(empty, ["Mouse"]).empty
