
import streamlit as st
import pickle
import numpy as np

st.title("Iris Flower Prediction")
st.write("Predict the Iris flower species")

import os
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "iris_model.pkl")
import os

st.write("Current folder:", os.getcwd())
st.write("App folder:", os.path.dirname(os.path.abspath(__file__)))
st.write("Files found:", os.listdir(os.path.dirname(os.path.abspath(__file__))))
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
    model = pickle.load(f)

sl = st.number_input("Sepal Length", 0.0, 10.0, 5.1)
sw = st.number_input("Sepal Width", 0.0, 10.0, 3.5)
pl = st.number_input("Petal Length", 0.0, 10.0, 1.4)
pw = st.number_input("Petal Width", 0.0, 10.0, 0.2)

if st.button("Predict"):
    result = model.predict([[sl, sw, pl, pw]])
    names = ["Setosa", "Versicolor", "Virginica"]
    st.success(f"Predicted Flower: {names[int(result[0])]}")
