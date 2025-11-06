import streamlit as st
import pandas as pd
import numpy as np
import os
from models_utils import load_model, train_and_save_model, generate_synthetic_data, predict_optimal_price


st.set_page_config(page_title="Dynamic Pricing Demo", layout="wide")


st.title("Dynamic Pricing Demo — Zenskar-style")
st.markdown("A small demo that predicts an *optimal* price given product and market features.")


# ensure model exists
model = load_model()
if model is None:
    with st.spinner("Training model on synthetic data (this happens once)..."):
        model = train_and_save_model(generate_synthetic_data(2000))
    st.success("Model trained and saved.")


col1, col2 = st.columns(2)
with col1:
    st.header("Input features")
    cost = st.number_input("Cost to company (₹)", min_value=1.0, value=20.0, step=1.0)
    base_demand = st.number_input("Base demand (units)", min_value=1.0, value=500.0)
    competitor_price = st.number_input("Competitor price (₹)", min_value=1.0, value=30.0, step=1.0)
    seasonality = st.slider("Seasonality multiplier", 0.5, 2.0, 1.0, 0.01)
    marketing = st.number_input("Marketing spend (₹)", min_value=0.0, value=2000.0)
    current_price = st.number_input("Current price (₹)", min_value=1.0, value=28.0)
    if st.button("Predict optimal price"):
        features = {
        "cost": cost,
        "base_demand": base_demand,
        "competitor_price": competitor_price,
        "seasonality": seasonality,
        "marketing": marketing,
        "current_price": current_price
        }
        pred = predict_optimal_price(model, features)
        st.metric(label="Suggested optimal price (₹)", value=f"{pred:.2f}")


with col2:
    st.header("Quick analysis")
    st.markdown("Model behaviour on synthetic dataset")
    if st.checkbox("Show synthetic dataset sample"):
        df = generate_synthetic_data(300)
        st.dataframe(df.sample(10))


    if st.checkbox("Show feature importance (approx)"):
        try:
    # RandomForest inside pipeline: named_steps
         importances = model.named_steps['rf'].feature_importances_
         feat_names = ["cost","base_demand","competitor_price","seasonality","marketing","current_price"]
         fi = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values('importance', ascending=False)
         st.table(fi)
        except Exception as e:
            st.write("Feature importance not available:", e)


st.markdown("---")


st.header("Experiment: Price sweep")
st.markdown("See how revenue changes if we sweep prices around the suggested price.")


# run an experiment
base_features = {
"cost": cost,
"base_demand": base_demand,
"competitor_price": competitor_price,
"seasonality": seasonality,
"marketing": marketing,
"current_price": current_price
}


suggested_price = predict_optimal_price(model, base_features)


prices = np.linspace(max(cost+0.5, suggested_price*0.5), suggested_price*1.6, 25)
revenues = []
for p in prices:
# quick synthetic demand function (same-ish as training):
    rel = p / max(1, competitor_price)
    demand = base_demand * (1 / (1 + 3 * (rel - 1))) * seasonality * (1 + 0.0001 * marketing)
    revenues.append(p * demand)


import plotly.express as px
st.caption("This demo uses a synthetic dataset and a simple RandomForest model for demonstration. For production, use real data, model validation, and explainability tools.")