import streamlit as st
import pandas as pd
import joblib

# =====================================
# Load Artifacts
# =====================================

model = joblib.load("models/stacking_regressor.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_names = joblib.load("models/feature_names.pkl")

# =====================================
# Page Config
# =====================================

st.set_page_config(
    page_title="Insurance Cost Prediction",
    page_icon="💰",
    layout="wide"
)

st.title("💰 Medical Insurance Cost Prediction")
st.write("Predict medical insurance charges using a Stacking Regressor.")

# =====================================
# Inputs
# =====================================

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 100, 30)
    bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
    children = st.slider("Children", 0, 10, 0)

with col2:
    sex = st.selectbox("Gender", ["female", "male"])
    smoker = st.selectbox("Smoker", ["no", "yes"])
    region = st.selectbox(
        "Region",
        ["northeast", "northwest", "southeast", "southwest"]
    )

# =====================================
# Feature Engineering
# =====================================

if bmi < 18.5:
    bmi_category = "Underweight"
elif bmi < 25:
    bmi_category = "Normal"
elif bmi < 30:
    bmi_category = "Overweight"
else:
    bmi_category = "Obese"

if age <= 30:
    age_group = "Young"
elif age <= 45:
    age_group = "Middle"
elif age <= 60:
    age_group = "Senior"
else:
    age_group = "Old"

age_bmi = age * bmi
family_size = children + 1
smoker_bmi = bmi * 2 if smoker == "yes" else bmi

# =====================================
# Predict
# =====================================

if st.button("Predict Insurance Charges"):

    input_dict = {

        "age": age,
        "bmi": bmi,
        "children": children,
        "age_bmi": age_bmi,
        "family_size": family_size,
        "smoker_bmi": smoker_bmi,

        "sex_male": 1 if sex == "male" else 0,

        "smoker_yes": 1 if smoker == "yes" else 0,

        "region_northwest": 1 if region == "northwest" else 0,
        "region_southeast": 1 if region == "southeast" else 0,
        "region_southwest": 1 if region == "southwest" else 0,

        "bmi_category_Underweight":
            1 if bmi_category == "Underweight" else 0,

        "bmi_category_Overweight":
            1 if bmi_category == "Overweight" else 0,

        "bmi_category_Obese":
            1 if bmi_category == "Obese" else 0,

        "age_group_Middle":
            1 if age_group == "Middle" else 0,

        "age_group_Senior":
            1 if age_group == "Senior" else 0,

        "age_group_Old":
            1 if age_group == "Old" else 0
    }

    input_data = pd.DataFrame([input_dict])

    # Match training columns exactly
    input_data = input_data.reindex(
        columns=feature_names,
        fill_value=0
    )

    # Scale
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)[0]

    st.success(
        f"Predicted Insurance Charges: ${prediction:,.2f}"
    )

    st.balloons()

# =====================================
# Footer
# =====================================

st.markdown("---")

st.markdown("""
### Model Information

**Model:** Stacking Regressor

**Base Models**
- Random Forest Regressor
- Gradient Boosting Regressor

**Meta Learner**
- Linear Regression
""")