import streamlit as st
import joblib 
import pandas as pd
model = joblib.load("linear_regression_boston_housing.joblib")

st.title("This model will predict the housing price on the basis of various features.")
feature_columns = [
    'area', 'bedrooms', 'bathrooms', 'stories', 'mainroad', 'guestroom',
    'basement', 'hotwaterheating', 'airconditioning', 'parking', 'prefarea',
    'furnishingstatus_semi-furnished', 'furnishingstatus_unfurnished'
]
def convert_sample_input():
    sample_values  = []
    for i in feature_columns:
        
        z = st.number_input(f"Enter the {i}")
        sample_values.append(z)
    return [sample_values]
sample_df = convert_sample_input()
submit_button = st.button("Submit the button.")

def get_the_value (sample_df):
    value_df = pd.DataFrame(sample_df,columns=feature_columns)
    predicted_value = model.predict(value_df)
    return predicted_value[0]

if submit_button :
    z = get_the_value(sample_df)
    st.write(f"the price of house is ",z)
   
 

    