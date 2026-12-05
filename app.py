"""Interactive Streamlit dashboard for association rules and product recommendations."""
import streamlit as st
import plotly.express as px
from apriori_recommendation_system import (
    load_transactions, create_basket, mine_itemsets_and_rules,
    recommend_items, customer_segmentation,
)

st.set_page_config(page_title="Apriori Recommendation System", page_icon="🛒", layout="wide")
st.title("🛒 Apriori Recommendation System")
st.caption("Market basket analysis · Association rules · Customer segmentation")

uploaded = st.file_uploader("Upload a transactions CSV (or use the example)", type="csv")
support = st.sidebar.slider("Minimum support", .01, 1.0, .18, .01)
confidence = st.sidebar.slider("Minimum confidence", .01, 1.0, .62, .01)
max_len = st.sidebar.slider("Maximum itemset length", 2, 5, 4)

try:
    transactions = load_transactions(uploaded if uploaded is not None else "data/transactions.csv")
    basket = create_basket(transactions)
    itemsets, rules = mine_itemsets_and_rules(basket, support, confidence, max_len)
    segments = customer_segmentation(transactions)
except (ValueError, OSError, KeyError) as err:
    st.error(str(err))
    st.stop()

a, b, c = st.columns(3)
a.metric("Transactions", len(basket))
b.metric("Frequent itemsets", len(itemsets))
c.metric("Association rules", len(rules))

st.subheader("Product recommendations")
selected = st.multiselect("Items already purchased", list(basket.columns),
                          default=list(basket.columns)[:2])
recommendations = recommend_items(rules, selected)
if recommendations.empty:
    st.info("No recommendations at these thresholds. Try lowering support or confidence.")
else:
    st.dataframe(recommendations, hide_index=True, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Frequent itemsets")
    st.dataframe(itemsets, hide_index=True, use_container_width=True)
with right:
    st.subheader("Association rules")
    st.dataframe(rules, hide_index=True, use_container_width=True)
    if not rules.empty:
        st.plotly_chart(px.bar(rules.head(15), x="antecedents", y="lift",
                               color="consequents", title="Top rules by lift"),
                        use_container_width=True)

st.subheader("K-Means customer segments")
st.dataframe(segments, hide_index=True, use_container_width=True)
if "cluster" in segments:
    st.plotly_chart(px.scatter(segments, x="transaction_count", y="total_spending",
                               color="segment", hover_data=["customer_id", "unique_items"],
                               title="Customer groups"), use_container_width=True)
st.download_button("Download association rules CSV", rules.to_csv(index=False),
                   "association_rules.csv", mime="text/csv")
