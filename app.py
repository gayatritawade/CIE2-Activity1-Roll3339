
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

st.set_page_config(page_title="Car Mileage Prediction", page_icon="🚗")

st.title("🚗 Car Mileage Prediction")
st.write("Predict car fuel efficiency using Multiple Linear Regression.")


@st.cache_resource
def train_model():
    try:
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"

        columns = [
            "mpg", "cylinders", "displacement", "horsepower",
            "weight", "acceleration", "model_year", "origin", "car_name"
        ]

        df = pd.read_csv(
            url,
            sep=r"\s+",
            names=columns,
            na_values="?",
            quotechar='"',
            engine="python"
        )

        df = df.dropna()

        features = [
            "cylinders", "displacement", "horsepower",
            "weight", "acceleration", "model_year", "origin"
        ]

        X = df[features]
        y = df["mpg"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = LinearRegression()
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        r2 = r2_score(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        return model, r2, rmse

    except Exception as e:
        st.error(f"Unable to load or train the model: {e}")
        st.stop()

model, r2, rmse = train_model()

st.subheader("Enter Car Details")

cylinders = st.selectbox("Cylinders", [3, 4, 5, 6, 8])
displacement = st.number_input("Displacement", 50.0, 500.0, 150.0)
horsepower = st.number_input("Horsepower", 40.0, 250.0, 100.0)
weight = st.number_input("Weight", 1500.0, 5500.0, 3000.0)
acceleration = st.number_input("Acceleration", 8.0, 25.0, 15.0)
model_year = st.slider("Model Year", 70, 82, 76)

origin = st.selectbox("Car Origin", ["USA", "Europe", "Japan"])
origin_value = {"USA": 1, "Europe": 2, "Japan": 3}[origin]

if st.button("Predict Mileage"):
    input_data = pd.DataFrame([[
        cylinders, displacement, horsepower,
        weight, acceleration, model_year, origin_value
    ]], columns=[
        "cylinders", "displacement", "horsepower",
        "weight", "acceleration", "model_year", "origin"
    ])

    result = model.predict(input_data)[0]

    st.success(f"Predicted Car Mileage: {result:.2f} MPG")

st.subheader("Model Performance")
st.write(f"R² Score: {r2:.4f}")
st.write(f"RMSE: {rmse:.4f}")
