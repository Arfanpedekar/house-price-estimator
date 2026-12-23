# 🏠 House Price Estimator

A Streamlit web app that estimates a house price (in ₹ lakh) from its area and number of bedrooms, using a Linear Regression model built with scikit-learn.

**Live demo:** https://house-price-estimator-0883.streamlit.app/

## Features
- Instant price estimate and price per sq ft
- Blueprint-style floor plan that changes with your inputs
- Chart comparing your home with the training data
- Breakdown of how the price is calculated
- Warning when the inputs fall outside the training data

## Model
| Item | Value |
|---|---|
| Algorithm | Linear Regression |
| Features | `Area_sqft`, `Bedrooms` |
| Target | `Price_Lakhs` |
| Data | 180 rows (70/30 train-test split, `random_state=42`) |
| R² score | 97.53% |
| RMSE | 2.81 lakh |

`price = 9.02 + 0.0441 × area + 3.10 × bedrooms`

## Project structure
```
├── app.py                  # Streamlit app
├── model.joblib            # Trained model
├── house_prices.csv        # Dataset
├── Practice.ipynb          # Training notebook
├── requirements.txt
└── .streamlit/config.toml  # Colour theme
```

## Run locally
Needs Python 3.12 or newer.
```bash
git clone https://github.com/Arfanpedekar/house-price-estimator.git
cd house-price-estimator
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
The model uses only two features and ignores location, age and amenities. It is a learning project, not a property valuation.

## Author
Arfan Pedekar · [GitHub](https://github.com/Arfanpedekar)
