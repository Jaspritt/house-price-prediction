# Sydney House Price Prediction

Predicting the house prices in Sydney using **Linear Regression** and **Random Forest Regressor**. 
This project demonstrates end-to-end workflow from data cleaning, analysis, modeling, to an interactive **Streamlit app**.

---

## Project Objective

Estimate the market price of properties based on its features such as number of bedrooms, bathrooms, parking, property size and suburb-level information.  
The goal is to build interpretable and accurate regression models to assist potential buyers, sellers, or real estate analysts.

---

## Dataset

- **Source:**  Kaggle: [Sydney housing dataset](https://www.kaggle.com/datasets/alexlau203/sydney-house-prices)
- **Size:** [11160] rows, [17] columns  
- **Target Variable:** `price`  
- **Processed Target for Modeling:** `log_price` (logarithmic transformation to stabilize variance)

---


## Project Structure
```
sydney-house-analytics/
├── data/                     #Raw and cleaned datasets.
├── models/           #Saved RF model and training features.
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   └── modeling.py
├── main.py                    #Full workflow script.
├── app.py                     #Streamlit interactive app.
├── requirements.txt
└── README.md
```


## How to install
### Clone the repository:
 ```bash
 git clone https://github.com/Jaspritt/house-price-prediction
 cd house-price-prediction
 ```

### Install dependencies:
```bash
 pip install -r requirements.txt
```

### Run app:
 ```bash
 streamlit run app\main.py
 ```



## Overview

## Data Cleaning and Feature Engineering

1. Removed missing or unrealistic `price` values (< 50,000 or > 10,000,000 AUD).  
2. Dropped rows with too many missing values.  
3. Cleaned unrealistic property features (Example: num_bed > 10, property_size < 50 or > 5000).  
4. Converted `date_sold` to datetime and extracted `year_sold` and `month_sold`.  
5. Applied log transformation on `price` -> `log_price` for regression modeling.  

---

## Exploratory Data Analysis (EDA)

- Examined target distribution (`log_price`).  
- Calculated correlation matrix to identify strongest predictors.  
- Checked multicollinearity using **Variance Inflation Factor (VIF)**.  

---

## Modeling

### 1. Baseline Linear Regression

- **Train/Test Split:** 80/20  
- **Evaluation Metrics:** R2, RMSE, MAE  

| Metric | Value |
|--------|-------|
| R2     | 0.72  |
| RMSE   | 0.28  |
| MAE    | 0.21  |

**Top Coefficients:**

| Feature | Coefficient |
|---------|-------------|
| suburb_lng | 0.648 |
| num_bath | 0.099 |
| num_bed | 0.076 |

---

### 2. Random Forest Regression

- **Train/Test Split:** 80/20  
- **Hyperparameters:** n_estimators=200, max_depth=20, min_samples_split=2, min_samples_leaf=1  
- **5-Fold Cross-Validation** used on training set.  

| Metric | Value |
|--------|-------|
| R2     | 0.83 |
| RMSE   | 0.21 |
| MAE    | 0.15 |
| CV Mean R2 | 0.83 |
| CV Std     | 0.014 |

**Top Feature Importances:**

| Feature | Importance |
|---------|------------|
| property_size | 0.121 |
| num_bed | 0.090 |
| num_bath | 0.073 |

---

## Feature Importance Visualization

Bar charts show the top predictors of Sydney house prices. Both Linear Regression coefficients and Random Forest importance scores are visualized.  

---

## Streamlit Deployment

Interactive app allows users to input property features and predicts price in AUD:
