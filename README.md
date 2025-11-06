# Dynamic Pricing Demo (Zenskar-style)


Small demo that predicts an "optimal" price given product & market features.


## Features
- Streamlit frontend (`app.py`) to interact with the model
- If no saved model is present, the app will train a simple model on synthetic data
- Dockerfile to containerize the app


## Run locally (without Docker)


1. Create virtualenv and install dependencies:


```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt