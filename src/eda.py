# src/eda.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

#Draws histogram of log_price:-
def plot_distribution(series, title="Distribution"):
    sns.histplot(series, kde=True)
    plt.title(title)
    plt.show()


#Computes the correlation between each feature and the target:-
def compute_correlation(df, target):
    corr = df.corr(numeric_only=True)
    return corr[target].sort_values(ascending=False)

#Function to plot the correlation matrix:-
def plot_heatmap(df):
    plt.figure(figsize=(10,8))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0)
    plt.show()


#Checks multicollinearity:-
def compute_vif(df, features):
    X = df[features]  #Select only the features for VIF calculation.
    X_const = add_constant(X)  #Add constant for VIF calculation.
    vif_data = pd.DataFrame()  #Create df.
    vif_data['feature'] = X_const.columns  #Add feature names.
    vif_data['VIF'] = [variance_inflation_factor(X_const.values, i)  #Calculate VIF for each feature.
                       for i in range(X_const.shape[1])]
    return vif_data