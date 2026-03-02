# src/data_preprocessing.py

import pandas as pd
import numpy as np


#Function to load the csv file:-
def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    return df


#Function to inspect the dataset:-
def inspect_data(df: pd.DataFrame):
    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nData Types:")
    print(df.dtypes)
    print("\nBasic Statistics:")
    print(df.describe())


# --------Preprocessing----------

#Clean the missing values:-
def clean_price_column(df: pd.DataFrame, price_column: str):
    df = df.dropna(subset=[price_column])  #Remove missing values from price col.

    #Remove unrealistic prices (extreme outliers):- 
    df = df[df[price_column] > 50000]   #Minimum logical threshold.
    df = df[df[price_column] < 10000000]  #Upper cap
    return df


#Handle the missing values:-
def handle_missing_values(df: pd.DataFrame):
    df = df.dropna(thresh=int(0.7 * df.shape[1]))  #Drop rows having many NaN.
    return df


#Function to removes values that are too far away from most other values:-
def remove_outliers_iqr(df: pd.DataFrame, column: str):
    Q1 = df[column].quantile(0.25)  #Calculate the first quartile.
    Q3 = df[column].quantile(0.75)  #Calculate the third quartile.
    IQR = Q3 - Q1  #Calculate the interquartile range.

    lower_bound = Q1 - 1.5 * IQR  #Calculate the lower bound. 
    upper_bound = Q3 + 1.5 * IQR  #Calculate the upper bound.

    df = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]  #Keep only the values within the bounds.

    return df



#Funstion to clean the unrealistic features:-
def clean_property_features(df: pd.DataFrame):
    df = df[df["num_bed"] <= 10]  #Remove bedroom.
    df = df[df["num_bath"] <= 10]  #Remove bath.
    df = df[df["num_parking"] <= 10]  #Remove parking.
    df = df[df["property_size"] > 50]  #If land size is less than 50, remove.
    df = df[df["property_size"] < 5000]  #If land size is more than 5000, remove.
 
    return df


#Function to convert the data:-
def convert_date_column(df: pd.DataFrame):
    df["date_sold"] = pd.to_datetime(
        df["date_sold"],
        format="%d/%m/%y",
        errors="coerce"
    )
    #Extract date features:-
    df["year_sold"] = df["date_sold"].dt.year
    df["month_sold"] = df["date_sold"].dt.month

    df = df.drop(columns=["date_sold"])  #Drop if the date is NaN.

    return df


#Funtion to use log transformation to understand the price pattern:-
def log_transform_price(df: pd.DataFrame, price_column: str):
    df["log_price"] = np.log(df[price_column])
    return df