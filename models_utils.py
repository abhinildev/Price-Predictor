import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from joblib import dump, load
import os

MODEL_PATH = "model.pkl"

def generate_synthetic_data(n=2000, random_state=42):
    rng = np.random.default_rng(random_state)
    cost = rng.uniform(5, 100, n)  # cost to company
    base_demand = rng.uniform(50, 2000, n)  # baseline demand
    competitor_price = cost + rng.normal(10, 15, n)
    seasonality = rng.uniform(0.6, 1.6, n)
    marketing = rng.uniform(0, 10000, n)
    price = cost + rng.normal(10, 30, n)  # starting price

    # demand elasticity: demand drops as price increases relative to competitor
    relative_price = price / np.maximum(1, competitor_price)
    demand = base_demand * (1 / (1 + 3 * (relative_price - 1))) * seasonality
    demand = demand * (1 + 0.0001 * marketing)

    # create synthetic target: optimal price
    optimal_price = cost + 0.2 * (competitor_price - cost) + 5 * (seasonality - 1) + (marketing / 20000) * 10
    optimal_price = np.clip(optimal_price, cost + 1, None)

    df = pd.DataFrame({
        "cost": cost,
        "base_demand": base_demand,
        "competitor_price": competitor_price,
        "seasonality": seasonality,
        "marketing": marketing,
        "current_price": price,
        "optimal_price": optimal_price
    })
    return df


def train_and_save_model(df=None, model_path=MODEL_PATH):
    if df is None:
        df = generate_synthetic_data()
    X = df[["cost", "base_demand", "competitor_price", "seasonality", "marketing", "current_price"]]
    y = df["optimal_price"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    pipeline.fit(X, y)
    dump(pipeline, model_path)
    return pipeline


def load_model(model_path=MODEL_PATH):
    if os.path.exists(model_path):
        return load(model_path)
    return None


def predict_optimal_price(model, features: dict):
    X = pd.DataFrame([features])
    pred = model.predict(X)[0]
    return float(pred)
