import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the GitHub Actions pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")
model = joblib.load(model_path)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Tourism Package Predictor", page_icon="✈️", layout="wide")
st.title("✈️ Wellness Tourism Package Purchase Predictor")
st.write("""
**Visit with Us** — Enter a customer's details below to predict whether they are likely to
purchase the new **Wellness Tourism Package**.
""")
st.divider()

# ── Input form ────────────────────────────────────────────────────────────────
st.subheader("Customer Details")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Personal Information**")
    age             = st.number_input("Age", min_value=18, max_value=70, value=35, step=1)
    gender          = st.selectbox("Gender", ["Male", "Female"])
    marital_status  = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
    occupation      = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    designation     = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income  = st.number_input("Monthly Income (₹)", min_value=10000, max_value=100000, value=20000, step=1000)
    city_tier       = st.selectbox("City Tier", [1, 2, 3])

with col2:
    st.markdown("**Travel Preferences**")
    number_of_persons   = st.number_input("Number of Persons Visiting", min_value=1, max_value=5, value=2, step=1)
    number_of_children  = st.number_input("Number of Children Visiting (< age 5)", min_value=0, max_value=5, value=0, step=1)
    number_of_trips     = st.number_input("Number of Trips (annual avg)", min_value=1, max_value=15, value=3, step=1)
    preferred_star      = st.selectbox("Preferred Property Star Rating", [3, 4, 5])
    passport            = st.selectbox("Holds a Passport?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    own_car             = st.selectbox("Owns a Car?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    product_pitched     = st.selectbox("Product Currently Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])

with col3:
    st.markdown("**Sales Interaction**")
    type_of_contact      = st.selectbox("Type of Contact", ["Company Invited", "Self Enquiry"])
    duration_of_pitch    = st.number_input("Duration of Pitch (minutes)", min_value=5, max_value=60, value=15, step=1)
    number_of_followups  = st.number_input("Number of Follow-ups", min_value=1, max_value=6, value=3, step=1)
    pitch_score          = st.slider("Pitch Satisfaction Score", min_value=1, max_value=5, value=3)

st.divider()

# ── Assemble input DataFrame (column names must match training data exactly) ──
input_data = pd.DataFrame([{
    "Age":                      age,
    "CityTier":                 city_tier,
    "DurationOfPitch":          duration_of_pitch,
    "NumberOfPersonVisiting":   number_of_persons,
    "NumberOfFollowups":        number_of_followups,
    "PreferredPropertyStar":    preferred_star,
    "NumberOfTrips":            number_of_trips,
    "Passport":                 passport,
    "PitchSatisfactionScore":   pitch_score,
    "OwnCar":                   own_car,
    "NumberOfChildrenVisiting": number_of_children,
    "MonthlyIncome":            monthly_income,
    "TypeofContact":            type_of_contact,
    "Occupation":               occupation,
    "Gender":                   gender,
    "ProductPitched":           product_pitched,
    "MaritalStatus":            marital_status,
    "Designation":              designation,
}])

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🔍 Predict Purchase Likelihood", type="primary"):
    prediction  = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")
    if prediction == 1:
        st.success(f"✅ This customer is **LIKELY to purchase** the Wellness Tourism Package")
    else:
        st.error(f"❌ This customer is **UNLIKELY to purchase** the Wellness Tourism Package")

    st.metric(label="Estimated Purchase Probability", value=f"{probability:.1%}")
