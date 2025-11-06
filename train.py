from .models_utils import generate_synthetic_data, train_and_save_model


if __name__ == "__main__":
    df = generate_synthetic_data(3000)
    model = train_and_save_model(df)
    print("Model trained and saved to model.pkl")