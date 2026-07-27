# House Price Prediction

Predicts a house's sale price from key property features, using a Random Forest
Regression model trained on the Ames Housing dataset (1,460 homes, Iowa, USA).

**Try it live:** [add your Streamlit link here after deployment]

## Problem
Home buyers and sellers often struggle to estimate a fair sale price. This
project predicts sale price from 8 key property characteristics.

## Approach
- Cleaned and explored the Ames Housing dataset (missing values, outliers)
- Selected 8 features with the strongest relationship to price: overall
  quality, living area, garage capacity, basement size, bathrooms, year
  built, bedrooms, and neighborhood
- Trained and compared 4 regression models (Linear Regression, Decision
  Tree, Random Forest, Gradient Boosting)
- Random Forest performed best and was deployed

## Result
- **R² Score:** 0.90
- **Mean Absolute Error:** ~$18,100

## Tech Stack
Python, Pandas, Scikit-learn, Streamlit

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
