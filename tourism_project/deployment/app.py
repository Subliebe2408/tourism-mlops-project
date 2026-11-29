
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load(
    "tourism_project/deployment/tourism_model.pkl"
)

st.title("Wellness Tourism Package Prediction")

st.write(
    "Predict whether a customer is likely to purchase the Wellness Tourism Package."
)

# User Inputs

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=30
)

monthly_income = st.number_input(
    "Monthly Income",
    min_value=1000,
    value=30000
)

city_tier = st.selectbox(
    "City Tier",
    [1, 2, 3]
)

passport = st.selectbox(
    "Passport",
    [0, 1]
)

own_car = st.selectbox(
    "Own Car",
    [0, 1]
)

if st.button("Predict"):

    sample = pd.DataFrame({

        "Age":[age],
        "TypeofContact":["Self Enquiry"],
        "CityTier":[city_tier],
        "DurationOfPitch":[15],
        "Occupation":["Salaried"],
        "Gender":["Male"],
        "NumberOfPersonVisiting":[2],
        "NumberOfFollowups":[3],
        "ProductPitched":["Basic"],
        "PreferredPropertyStar":[3],
        "MaritalStatus":["Married"],
        "NumberOfTrips":[2],
        "Passport":[passport],
        "PitchSatisfactionScore":[3],
        "OwnCar":[own_car],
        "NumberOfChildrenVisiting":[0],
        "Designation":["Executive"],
        "MonthlyIncome":[monthly_income]
    })

    prediction = model.predict(sample)

    if prediction[0] == 1:
        st.success(
            "Customer is likely to purchase the package."
        )
    else:
        st.error(
            "Customer is unlikely to purchase the package."
        )
