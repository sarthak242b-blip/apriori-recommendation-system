"""Apriori market basket analysis, recommendations, and K-Means segmentation."""
from __future__ import annotations
import argparse
from itertools import combinations
from pathlib import Path
import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def load_transactions(csv_path):
    data = pd.read_csv(csv_path)
    missing = {"transaction_id", "item"} - set(data.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")
    data = data.dropna(subset=["transaction_id", "item"]).copy()
    data["transaction_id"] = data["transaction_id"].astype(str)
    data["item"] = data["item"].astype(str).str.strip()
    data = data[data["item"].ne("")]
    if data.empty:
        raise ValueError("No valid transactions")
    if "customer_id" not in data:
        data["customer_id"] = data["transaction_id"]
    data["customer_id"] = data["customer_id"].fillna(data["transaction_id"]).astype(str)
    for col, default in [("quantity", 1), ("price", 1.)]:
        if col not in data:
            data[col] = default
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[col].isna().any() or (data[col] < 0).any():
            raise ValueError(f"{col} must contain nonnegative numeric values")
    return data


def create_basket(transactions):
    """One boolean feature for every product purchased in each transaction."""
    return pd.crosstab(transactions["transaction_id"], transactions["item"]) > 0


def mine_itemsets_and_rules(basket, min_support=0.18, min_confidence=0.62, max_len=4):
    """Apriori candidate pruning followed by association-rule generation."""
    if not (0 < min_support <= 1 and 0 < min_confidence <= 1 and max_len >= 1):
        raise ValueError("Thresholds must be in (0,1], max_len >= 1")
    if basket.empty:
        raise ValueError("No transactions")
    support = {}
    previous = set()
    for name in basket.columns:
        items = frozenset([name])
        score = float(basket[name].mean())
        if score + 1e-12 >= min_support:
            support[items] = score
            previous.add(items)
    for length in range(2, min(max_len, len(basket.columns)) + 1):
        candidates = set()
        for a, b in combinations(sorted(previous, key=lambda s: sorted(s)), 2):
            candidate = a | b
            if len(candidate) == length and all(
                frozenset(part) in previous
                for part in combinations(candidate, length-1)
            ):
                candidates.add(candidate)
        current = set()
        for candidate in candidates:
            score = float(basket[list(candidate)].all(axis=1).mean())
            if score + 1e-12 >= min_support:
                support[candidate] = score
                current.add(candidate)
        if not current:
            break
        previous = current
    itemsets = pd.DataFrame(
        [{"itemsets": ", ".join(sorted(k)), "length": len(k), "support": v}
         for k, v in support.items()],
        columns=["itemsets", "length", "support"],
    ).sort_values(["length", "support", "itemsets"], ascending=[True, False, True])
    rules = []
    for items, sup in support.items():
        for n in range(1, len(items)):
            for subset in combinations(sorted(items), n):
                ant = frozenset(subset)
                con = items - ant
                confidence = sup / support[ant]
                if confidence + 1e-12 >= min_confidence:
                    rules.append({
                        "antecedents": ", ".join(sorted(ant)),
                        "consequents": ", ".join(sorted(con)),
                        "support": sup,
                        "confidence": confidence,
                        "lift": confidence / support[con],
                    })
    rule_df = pd.DataFrame(
        rules, columns=["antecedents", "consequents", "support", "confidence", "lift"]
    ).sort_values(["lift", "confidence", "support"], ascending=False)
    return itemsets.reset_index(drop=True), rule_df.reset_index(drop=True)


def recommend_items(rules, purchased_items, top_n=5):
    purchased = set(purchased_items)
    matches = []
    for r in rules.itertuples(index=False):
        if set(r.antecedents.split(", ")).issubset(purchased):
            for item in set(r.consequents.split(", ")) - purchased:
                matches.append({
                    "item": item, "confidence": r.confidence,
                    "lift": r.lift, "support": r.support,
                })
    if not matches:
        return pd.DataFrame(columns=["item", "confidence", "lift", "support"])
    return (pd.DataFrame(matches).groupby("item", as_index=False)
            .agg(confidence=("confidence", "max"),
                 lift=("lift", "max"), support=("support", "max"))
            .sort_values(["lift", "confidence"], ascending=False)
            .head(top_n).reset_index(drop=True))


def customer_segmentation(transactions, clusters=3):
    data = transactions.assign(spending=transactions["quantity"] * transactions["price"])
    customers = (data.groupby("customer_id")
                 .agg(total_spending=("spending", "sum"),
                      transaction_count=("transaction_id", "nunique"),
                      unique_items=("item", "nunique"))
                 .reset_index())
    k = min(clusters, len(customers))
    if k <= 1:
        customers["segment"] = "Single segment"
        return customers
    features = ["total_spending", "transaction_count", "unique_items"]
    x = StandardScaler().fit_transform(customers[features])
    customers["cluster"] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(x)
    ordering = customers.groupby("cluster")["total_spending"].mean().sort_values().index
    names = (["Low Value", "High Value"] if k == 2 else
             ["Low Value", "Medium Value", "High Value"] if k == 3 else
             [f"Segment {i+1}" for i in range(k)])
    customers["segment"] = customers["cluster"].map(dict(zip(ordering, names)))
    return customers


def save_visualizations(rules, folder):
    if rules.empty:
        return
    top = rules.head(50)
    matrix = top.pivot_table(
        index="antecedents", columns="consequents", values="lift", aggfunc="max")
    px.imshow(matrix, aspect="auto", labels={"color": "Lift"},
              title="Top Association Rules — Lift").write_html(folder / "association_heatmap.html")
    graph = nx.Graph()
    for r in top.itertuples(index=False):
        for a in r.antecedents.split(", "):
            for b in r.consequents.split(", "):
                graph.add_edge(a, b, lift=float(r.lift))
    pos = nx.spring_layout(graph, seed=42)
    ex, ey = [], []
    for u, v in graph.edges:
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        ex.extend([x0, x1, None])
        ey.extend([y0, y1, None])
    names = list(graph.nodes)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in names], y=[pos[n][1] for n in names],
        mode="markers+text", text=names, textposition="top center"))
    fig.update_layout(title="Product Association Network", showlegend=False,
                      xaxis_visible=False, yaxis_visible=False)
    fig.write_html(folder / "association_network.html")


def main():
    parser = argparse.ArgumentParser(description="Apriori recommendation system")
    parser.add_argument("--csv", default="data/transactions.csv")
    parser.add_argument("--min-support", type=float, default=0.18)
    parser.add_argument("--min-confidence", type=float, default=0.62)
    parser.add_argument("--max-len", type=int, default=4)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    folder = Path(args.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    tx = load_transactions(args.csv)
    basket = create_basket(tx)
    frequent, rules = mine_itemsets_and_rules(
        basket, args.min_support, args.min_confidence, args.max_len)
    frequent.to_csv(folder / "frequent_itemsets.csv", index=False)
    rules.to_csv(folder / "association_rules.csv", index=False)
    customer_segmentation(tx).to_csv(folder / "customer_segments.csv", index=False)
    save_visualizations(rules, folder)
    print(f"Transactions: {len(basket)} | Itemsets: {len(frequent)} | Rules: {len(rules)}")
    print(recommend_items(rules, ["Laptop", "Mouse"]).to_string(index=False))
    print(f"Saved output to {folder.resolve()}")


if __name__ == "__main__":
    main()
