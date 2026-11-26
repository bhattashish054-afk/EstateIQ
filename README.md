# EstateIQ — House Price Prediction

🚀 **Live App:** [Open EstateIQ](https://estateiq-house-price-prediction.streamlit.app/)

EstateIQ is a Streamlit-based real estate analytics and house-price prediction demo using the Ames Housing dataset.

## Features
- Overview dashboard with dataset KPIs and charts
- Market Analytics for price drivers and correlations
- Neighborhood Explorer
- AI Price Predictor form
- Model Lab with Random Forest evaluation (MAE, RMSE, R²)

## Setup
1. Place the Kaggle Ames Housing training CSV at `data/train.csv`.
2. Install dependencies: `pip install -r requirements.txt`
3. Run: `streamlit run app.py`

## Dataset
This app expects the Ames Housing training dataset and a target column named `SalePrice`.
