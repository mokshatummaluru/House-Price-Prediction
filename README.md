# House Price Prediction Project

This project predicts house prices based on various features using a **Linear Regression** model. It includes data preprocessing, model training, evaluation, and visualization.

---

## Project Overview

The project uses a dataset (`Housing.csv`) containing features such as:

- `bedrooms`
- `bathrooms`
- `sqft_living`
- `sqft_lot`
- `floors`
- `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`, `furnishingstatus` (categorical features)
- And more…

The machine learning model predicts the price of a house based on these features.

---

## Features

- **Data Preprocessing**: Handles categorical features using one-hot encoding.  
- **Model Training**: Uses Linear Regression from scikit-learn.  
- **Evaluation**: Outputs Mean Absolute Error (MAE) and R-squared (R²) score.  
- **Visualization**: Saves an `actual_vs_predicted.png` plot in a `plots/` folder.  
- **New House Prediction**: Demonstrates predicting the price for a new custom-defined house.

---

## Prerequisites

You need Python installed along with the following libraries:

- pandas  
- numpy  
- matplotlib  
- scikit-learn  

Install them using pip:

```bash
pip install pandas numpy matplotlib scikit-learn
