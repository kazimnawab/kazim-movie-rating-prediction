# Movie Rating Prediction using Linear Regression

# Step 1: Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Step 2: Load Dataset
ratings = pd.read_csv(r"c:\Users\PC\Desktop\arch intership\rating.csv")

# Display first few rows
print(ratings.head())

# Step 3: Select Features and Target
X = ratings[['userId', 'movieId']]
y = ratings['rating']

# Step 4: Split Data into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 6: Make Predictions
y_pred = model.predict(X_test)

# Step 7: Evaluate Model Performance
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nModel Performance")
print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))

# Step 8: Predict Rating for a New User-Movie Pair
new_data = pd.DataFrame({
    'userId': [3],
    'movieId': [500]
})
predicted_rating = model.predict(new_data)

print("\nPredicted Rating:")
print("User 1 may rate Movie 50:", round(predicted_rating[0], 2))