# House-Price-Prediction-using-Random-Forest-Regression
This project predicts house prices using Machine Learning with the Random Forest Regressor algorithm.
The dataset is cleaned, preprocessed, encoded, scaled, and trained to predict house prices accurately.
The project also includes an automated Exploratory Data Analysis (EDA) report using ydata-profiling.
Technologies Used
Python
Pandas
NumPy
Scikit-learn
ydata-profiling
Machine Learning Algorithm
Random Forest Regressor
Dataset Features
The dataset contains multiple house-related features used to predict:
TARGET(PRICE_IN_LACS)
Target variable:
House Price in Lacs
Project Workflow
1. Import Libraries
import pandas as pd
import numpy as np
2. Load Dataset
df = pd.read_csv("house.csv")
Check columns:
print(df.columns)
Display first 5 rows:
df.head()
3. Remove Duplicate Data
df = df.drop_duplicates()
This removes duplicate rows from the dataset.
4. Generate EDA Report
from ydata_profiling import ProfileReport
profile = ProfileReport(df)
profile.to_file('report.html')
This creates a detailed Exploratory Data Analysis report including:
Missing values
Correlations
Feature distributions
Data statistics
Data types
Library Documentation:
ydata-profiling Documentation
5. Convert Categorical Features
df = pd.get_dummies(df)
This converts categorical columns into numerical format using One-Hot Encoding.
6. Feature Selection
X = df.drop(['TARGET(PRICE_IN_LACS)'], axis=1)
y = df['TARGET(PRICE_IN_LACS)']
X → Input features
y → Target variable
7. Train-Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    shuffle=False
)

Dataset split:
75% Training Data
25% Testing Data
8. Feature Scaling
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
This standardizes the feature values for better model performance.
9. Model Training
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()
model.fit(X_train, y_train)
The Random Forest model is trained using the training dataset.
10. Prediction
y_pred = model.predict(X_test)
The model predicts house prices on unseen test data.
11. Model Evaluation
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
print("MSE : ", mean_squared_error(y_test, y_pred))
print("MAE : ", mean_absolute_error(y_test, y_pred))
print("R2_score : ", r2_score(y_test, y_pred))

Evaluation Metrics:
Mean Squared Error (MSE)
Mean Absolute Error (MAE)
R² Score
12. Training and Testing Accuracy
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print("Train : ", train_score)
print("Test : ", test_score)
This compares training and testing performance to detect overfitting.
Example Output
MSE :  12.45
MAE :  2.67
R2_score :  0.91

Train :  0.98
Test :  0.91
Installation
Clone the repository:
git clone <your-github-repository-link>

Install dependencies:
pip install pandas numpy scikit-learn ydata-profiling

Run the project:
python app.py
Project Structure
house-price-prediction/
│
├── house.csv
├── app.py
├── report.html
├── README.md
└── requirements.txt
