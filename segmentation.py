import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

import recommender as rec

st.set_page_config(page_title="Customer Segmentation & Recommender", layout="wide")

FEATURES = ["Age", "Income", "Total_Spending", "NumWebPurchases",
            "NumStorePurchases", "NumWebVisitsMonth", "Recency"]


# ---------------------------------------------------------------------------
# Load the model and data once (cached, so it doesn't reload on every click)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    kmeans = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    with open("cluster_names.json") as f:
        names = {int(k): v for k, v in json.load(f).items()}
    return kmeans, scaler, names


@st.cache_data
def load_data():
    customers = pd.read_csv("customers.csv")
    products = pd.read_csv("products.csv")
    profiles = rec.segment_profiles(customers)
    return customers, products, profiles


kmeans, scaler, cluster_names = load_model()
customers, products, profiles = load_data()


# ---------------------------------------------------------------------------
# Helper: show 3 recommended products as cards
# ---------------------------------------------------------------------------
def show_recommendations(picks):
    cols = st.columns(len(picks))
    for col, (_, p) in zip(cols, picks.iterrows()):
        with col:
            with st.container(border=True):
                st.markdown(f"**{p['name']}**")
                st.markdown(f"### ${p['price']:.2f}")
                tags = f"{p['category']} · {p['tier']}"
                if p["on_deal"]:
                    tags += " · :red[On sale]"
                st.caption(tags)
                st.write(p["reason"])


st.title("Customer Segmentation & Product Recommender")
st.write("K-Means groups customers into 6 segments. The recommender picks 3 products for each customer.")

tab_new, tab_existing, tab_segments = st.tabs(["New customer", "Existing customer", "Segments overview"])


# ---------------------------------------------------------------------------
# Tab 1: a new customer typed in by hand
# ---------------------------------------------------------------------------
with tab_new:
    left, right = st.columns(2)

    with left:
        st.subheader("Customer details")
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        income = st.number_input("Income ($ per year)", min_value=0, max_value=200000, value=50000, step=1000)
        num_web_purchases = st.number_input("Web purchases", min_value=0, max_value=100, value=5)
        num_store_purchases = st.number_input("Store purchases", min_value=0, max_value=100, value=5)
        num_web_visits = st.number_input("Web visits per month", min_value=0, max_value=50, value=5)
        recency = st.number_input("Days since last purchase", min_value=0, max_value=365, value=30)
        deals = st.number_input("Purchases made on a deal", min_value=0, max_value=20, value=2)

    with right:
        st.subheader("Spending per category ($, last 2 years)")
        spending = {
            "Wines": st.number_input("Wines", min_value=0, max_value=3000, value=300),
            "Fruits": st.number_input("Fruits", min_value=0, max_value=1000, value=20),
            "Meat": st.number_input("Meat", min_value=0, max_value=3000, value=150),
            "Fish": st.number_input("Fish", min_value=0, max_value=1000, value=30),
            "Sweets": st.number_input("Sweets", min_value=0, max_value=1000, value=20),
            "Gold": st.number_input("Gold", min_value=0, max_value=1000, value=40),
        }
        total_spending = sum(spending.values())
        st.metric("Total spending", f"${total_spending:,}")

    if st.button("Find segment and recommend", type="primary"):
        features = pd.DataFrame([{
            "Age": age, "Income": income, "Total_Spending": total_spending,
            "NumWebPurchases": num_web_purchases, "NumStorePurchases": num_store_purchases,
            "NumWebVisitsMonth": num_web_visits, "Recency": recency,
        }])[FEATURES]
        cluster = int(kmeans.predict(scaler.transform(features))[0])
        segment = cluster_names[cluster]

        customer = pd.Series({"Segment": segment, "Income": income,
                              "NumDealsPurchases": deals, **spending})
        picks = rec.recommend(customer, products, profiles)

        st.success(f"Segment {cluster}: **{segment}**")
        st.subheader("Recommended for this customer")
        show_recommendations(picks)


# ---------------------------------------------------------------------------
# Tab 2: look up a customer already in the dataset
# ---------------------------------------------------------------------------
with tab_existing:
    labels = {row.ID: f"{row.ID} · {row.first_name} {row.last_name} ({row.Segment})"
              for row in customers.itertuples()}
    customer_id = st.selectbox("Choose a customer", options=list(labels), format_func=labels.get)

    c = customers[customers["ID"] == customer_id].iloc[0]

    st.subheader(f"{c['first_name']} {c['last_name']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Segment", c["Segment"])
    m2.metric("Income", f"${c['Income']:,.0f}")
    m3.metric("Age", int(c["Age"]))
    m4.metric("Deal purchases", int(c["NumDealsPurchases"]))

    st.caption("Spending per category ($)")
    st.bar_chart(c[rec.CATEGORIES].astype(float), horizontal=True)

    st.subheader("Recommended products")
    show_recommendations(rec.recommend(c, products, profiles))


# ---------------------------------------------------------------------------
# Tab 3: what each segment looks like
# ---------------------------------------------------------------------------
with tab_segments:
    summary = (customers.groupby("Segment")
               .agg(Customers=("ID", "count"),
                    Avg_age=("Age", "mean"),
                    Avg_income=("Income", "mean"),
                    Avg_spending=("Total_Spending", "mean"),
                    Avg_deal_purchases=("NumDealsPurchases", "mean"))
               .round(0)
               .sort_values("Avg_spending", ascending=False))
    st.subheader("The 6 segments")
    st.dataframe(summary, width="stretch")

    st.subheader("Share of spending per category")
    st.caption("This is the 'people like you' table the recommender uses.")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(profiles, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    st.pyplot(fig)
