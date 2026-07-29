import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

# Load trained model and neighborhood list
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("neighborhoods.pkl", "rb") as f:
    neighborhoods = pickle.load(f)

st.title("🏠 House Price Prediction")
st.write(
    "This app predicts a house's sale price using a **Random Forest Regression** "
    "model trained on the Ames Housing dataset (1,460 homes, R² ≈ 0.90)."
)

st.divider()
st.subheader("Enter Property Details")

col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider("Overall Quality (1 = Poor, 10 = Excellent)", 1, 10, 5)
    gr_liv_area = st.number_input("Above Ground Living Area (sq ft)", min_value=300, max_value=6000, value=1500)
    garage_cars = st.slider("Garage Capacity (number of cars)", 0, 4, 2)
    total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", min_value=0, max_value=6000, value=800)

with col2:
    full_bath = st.slider("Full Bathrooms", 0, 4, 2)
    year_built = st.number_input("Year Built", min_value=1870, max_value=2026, value=2000)
    bedrooms = st.slider("Bedrooms Above Ground", 0, 8, 3)
    neighborhood = st.selectbox("Neighborhood", neighborhoods)

st.divider()

if st.button("Predict Sale Price", type="primary"):
    neigh_encoded = neighborhoods.index(neighborhood)
    input_data = np.array([[overall_qual, gr_liv_area, garage_cars, total_bsmt_sf,
                             full_bath, year_built, bedrooms, neigh_encoded]])
    prediction = model.predict(input_data)[0]

    st.success(f"### Estimated Sale Price: ${prediction:,.0f}")
    st.caption(
        "Prediction based on a Random Forest model trained on historical Ames, Iowa "
        "housing data. For demonstration purposes only."
    )

# st.divider()
# with st.expander("About this project"):
#     st.write(
#         "- **Model:** Random Forest Regressor (200 trees)\n"
#         "- **Dataset:** Ames Housing dataset — 1,460 records, 8 selected features\n"
#         "- **Performance:** R² ≈ 0.90, MAE ≈ $18,100\n"
#         "- **Built by:** Nisha Kumari — "
#         "[GitHub](https://github.com/) | [Portfolio](https://vercel.app/)"
#     )
