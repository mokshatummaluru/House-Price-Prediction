import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os

# Step 1: Load the dataset
# The CSV file is provided in the virtual environment.
try:
    df = pd.read_csv("Housing.csv")
except FileNotFoundError:
    print("Error: The file 'Housing.csv' was not found.")
    print("Please make sure the file is in the same directory as the script.")
    exit()

print("Dataset loaded successfully.")

# Step 2: Data Preprocessing
# The dataset contains categorical features that need to be converted to a numerical format.
# We'll use one-hot encoding for this.
categorical_cols = df.select_dtypes(include=['object']).columns
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Step 3: Define features (X) and target (y)
# The target variable is 'price', and all other columns are features.
X = df.drop('price', axis=1)
y = df['price']

# Step 4: Split the data into training and testing sets
# We'll use 80% of the data for training and 20% for testing.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Data split into training ({X_train.shape[0]} samples) and testing ({X_test.shape[0]} samples) sets.")

# Step 5: Initialize and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

print("Model training complete.")

# Step 6: Make predictions on the test data
y_pred = model.predict(X_test)

# Step 7: Evaluate the model's performance
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"R-squared (R2) Score: {r2:.4f}")
print("-" * 25)

# Step 8: Plotting actual vs. predicted values
# This visualizes how well the model's predictions align with the actual prices.
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs. Predicted House Prices")
plt.grid(True)

# Save the plot to the 'plots' folder.
# First, check if the directory exists. If not, create it.
plot_dir = "plots"
if not os.path.exists(plot_dir):
    os.makedirs(plot_dir)

plt.savefig(os.path.join(plot_dir, "actual_vs_predicted.png"))
print(f"Plot saved to '{plot_dir}/actual_vs_predicted.png'")
#plt.show()

# Step 9: Predict the price of a new house not in the dataset
# You must create a DataFrame with the same columns as the training data, in the same order.
# The values for categorical features should correspond to the one-hot encoded columns.
# For example, to represent a house with furnishingstatus 'furnished', you would set 'furnishingstatus_furnished' to 1 and other furnishingstatus columns to 0.

# Define the data for the new house.
new_house_data = {
    'area': [6500],
    'bedrooms': [4],
    'bathrooms': [2],
    'stories': [2],
    'mainroad_yes': [1],
    'guestroom_yes': [0],
    'basement_yes': [1],
    'hotwaterheating_yes': [0],
    'airconditioning_yes': [1],
    'parking': [1],
    'prefarea_yes': [1],
    'furnishingstatus_semi-furnished': [0],
    'furnishingstatus_unfurnished': [0]
}

# Create a DataFrame for the new house with the correct column order
new_house_df = pd.DataFrame(new_house_data)

# Re-index the DataFrame to match the columns of the training data (X_train)
# This is crucial to ensure the model receives features in the expected order.
new_house_df = new_house_df.reindex(columns=X_train.columns, fill_value=0)

# Make the prediction for the new house
predicted_new_price = model.predict(new_house_df)

print("\n--- New House Prediction ---")
print(f"Predicted price for the new house: ${predicted_new_price[0]:,.2f}")
print("-" * 25)
