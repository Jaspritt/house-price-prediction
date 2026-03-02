# app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib

#Load the trained Random forest model:-
model = joblib.load("models/rf_sydney_house.pkl")

#Load the all training features list:-
train_features = joblib.load("models/train_features.pkl")

st.set_page_config(page_title="Sydney House Price Predictor", layout="centered")
st.title("Sydney House Price Predictor")
st.write("Enter the property details below to predict the house price.")

# -------- USER INPUTS ----------------
num_bed = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
num_bath = st.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2)
num_parking = st.number_input("Number of Parking Spaces", min_value=0, max_value=10, value=1)
property_size = st.number_input("Property Size (sqm)", min_value=50, max_value=5000, value=150)
suburb_population = st.number_input("Suburb Population", min_value=1000, max_value=500000, value=50000)


#Create the dataframe from the user inputs:-
input_df = pd.DataFrame({
    "num_bed": [num_bed],
    "num_bath": [num_bath],
    "num_parking": [num_parking],
    "property_size": [property_size],
    "suburb_population": [suburb_population]
})


#Adding missing features with default values and reorder:-
for col in train_features:
    if col not in input_df.columns:
        input_df[col] = 0  #Default to 0.
        
input_df = input_df[train_features]  #Reorder.

#Create the predict Button
if st.button("Predict Price"):
    log_price_pred = model.predict(input_df)[0]  #Models predict the 'log_price'.
    price_pred = np.exp(log_price_pred)  #Convert 'log_price' back to normal price.

    st.success(f"Predicted House Price: AUD {price_pred:,.0f}")