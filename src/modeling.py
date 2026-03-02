# src/modeling.py

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


#Function to predict log_price of a Sydney house using the features:-
def baseline_linear_regression(df, model_target, target):

    model_features = [
        col for col in df.columns 
        if col not in [target, model_target]
        and pd.api.types.is_numeric_dtype(df[col])  #Select numberic except 'log_price' and 'price'.
    ]
    
    #Prepare X, y:-
    X = df[model_features] 
    y = df[model_target]  #Select 'log_price'.

    #Train/test split (80/20):-
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    #Train model:-
    lr = LinearRegression()  #Use linear regression formula.
    lr.fit(X_train, y_train)

    #Predict:-
    y_pred = lr.predict(X_test)  #Predict log_price for the test set.
    y_pred_price = np.exp(y_pred)  #Convert log_price to price.

    #Evaluate:-
    r2 = r2_score(y_test, y_pred)  #Measure price variation.
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))  #Measure average prediction error.
    mae = mean_absolute_error(y_test, y_pred)  #Difference between predicted and actual log_price.

    #Coefficients (How the feature affects price:):-
    coeff_df = X_train.columns.to_frame(name="feature")
    coeff_df["coefficient"] = lr.coef_  #Add the coefficients to the df.
    coeff_df = coeff_df.sort_values(by="coefficient", ascending=False)

    return r2, rmse, mae, coeff_df


#Function to compute Random forest:-
def random_forest_regression(df, model_target, target):

    #Prepare x, y:-
    X = df.select_dtypes(include=np.number).drop(columns=[model_target, target])  #Select numberic except 'log_price' and 'price'.
    y = df[model_target]  #Select 'log_price'

    #Train/test split (80/20):-
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    #Train Random Forest & Hyperparameters:-
    rf = RandomForestRegressor(
        n_estimators= 200,  #Number of trees.
        max_depth= 20,  #Max dept of each tree.
        min_samples_leaf= 1,  #Min sample per leaf.
        min_samples_split= 2,  #Min samples to spilt a node.
        random_state=42,
        n_jobs=-1  #Use all CPU cores.
        )
    
    # 5-Fold CV on training set:-
    cv_scores = cross_val_score(
        rf, X_train, y_train,
        cv=5,
        scoring='r2',
        n_jobs=-1 
    )

    #Fit the model on the full training sets:-
    rf.fit(X_train, y_train)
    
    #Prdict on test set:-
    y_pred = rf.predict(X_test)

    #Evaluate:-
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    cv_mean_r2 =  cv_scores.mean()
    cv_std =  cv_scores.std()

    #Important features:-
    imp_df = pd.DataFrame({
        "feature": X_train.columns,
        "importance": rf.feature_importances_
        })
    
    #Save trained model:-
    joblib.dump(rf, "models/rf_sydney_house.pkl")
    print("Random Forest model saved!")

    #Save all training feature names (User input):-
    joblib.dump(list(X_train.columns), "models/train_features.pkl")
        
    return r2, rmse, mae, cv_mean_r2, cv_std, imp_df


#Function to show which feature is important for housing:-
def plot_feature_importance(imp_df, top_n=10):
    imp_df = imp_df.sort_values(by="importance", ascending=False)
    plt.figure(figsize=(10,6))
    sns.barplot(x="importance", y="feature", data=imp_df.head(top_n))  #palette="viridis"
    plt.title(f"Top {top_n} Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.show()

