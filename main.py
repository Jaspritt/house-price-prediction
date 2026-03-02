# main.py

import numpy as np
import pandas as pd
from src.data_preprocessing import (
load_data, inspect_data, clean_price_column, 
handle_missing_values, remove_outliers_iqr, 
clean_property_features, convert_date_column, log_transform_price)
from src.eda import plot_distribution, compute_correlation, plot_heatmap, compute_vif
from src.modeling import (
    baseline_linear_regression,
    random_forest_regression,
    plot_feature_importance)


#Define the path of the csv dataset:-
PATH = "data/domain_properties.csv"
TARGET = "price" 


def main():
    df = load_data(PATH)   #Load the dataset.
    #print(df["date_sold"].head())
    inspect_data(df)

    print("------ Phase 0: CLEANING --------")

    df = clean_price_column(df, TARGET)
    df = clean_property_features(df)
    df = convert_date_column(df)
    df = handle_missing_values(df)
    df = log_transform_price(df, TARGET)
    df = remove_outliers_iqr(df, "log_price")


    
    print("\n------ AFTER CLEANING INFO --------")
    print("Shape after cleaning:", df.shape)
    print(f"\n Columns: {df.columns.tolist()}")

    df.to_csv("data/cleaned_sydney_house_prices.csv", index=False)
    print("\nCleaned dataset saved.")

    
    # ------ PHASE 1: QUANTITATIVE EDA -------
    print("\n------ PHASE 1: QUANTITATIVE EDA ------- ")

    MODEL_TARGET = "log_price"

    #Check wherther the log_price behaves like a normal distrubution:-
    plot_distribution(df[MODEL_TARGET], title="log_price Distribution")
    print("Skewness:", df[MODEL_TARGET].skew())

    #Calculate the correlation between each feature and log_price:-
    corr_target = compute_correlation(df, MODEL_TARGET)
    print("Top 5 correlated features with log_price:\n", corr_target.head())
    plot_heatmap(df)  #Creates correlation matrix.

    #Calculate the VIF:-
    model_features = [
        col for col in df.columns
        if col not in [TARGET, MODEL_TARGET] 
        and pd.api.types.is_numeric_dtype(df[col])  #Get only numberic values.
    ]
    
    vif_table = compute_vif(df, model_features)  #Calculate VIF for each predictor.
    print("VIF Table:\n", vif_table.sort_values(by='VIF', ascending=False))


    # ------- PHASE 2: BASELINE LINEAR REGRESSION -------
    print("\n------- PHASE 2: BASELINE LINEAR REGRESSION -------")

    r2, rmse, mae, coeff_df = baseline_linear_regression(df, MODEL_TARGET, TARGET)
    print("R²:", r2)
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("Top coefficients:\n", coeff_df.head())



    # ------- PHASE 3: RANDOM FOREST -------
    print("\n ------- PHASE 3: RANDOM FOREST -------")
    r2_rf, rmse_rf, mae_rf, cv_mean_r2, cv_std, importance_df= random_forest_regression(df, MODEL_TARGET, TARGET)
    print("R²:", r2_rf)
    print("RMSE:", rmse_rf)
    print("MAE:", mae_rf)
    print("CV Mean R²:", cv_mean_r2)
    print("CV Std:",cv_std)
    print(importance_df.head())
    plot_feature_importance(importance_df)  #Show the bar-graph for imporatant feature.


    #--------- Linear Regression vs Random Forest ------------
    print("\n ----- Linear Regression vs Random Forest -------")
    comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "R2": [r2, r2_rf],
    "RMSE": [rmse, rmse_rf],
    "MAE": [mae, mae_rf]
    })
    print(comparison)
    


if __name__ == "__main__":
    main()