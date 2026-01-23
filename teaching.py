# ---------------------------------------
# 1. Import required libraries
# ---------------------------------------
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ---------------------------------------
# 2. Load the dataset
# ---------------------------------------
data = pd.read_csv("D:\mushrooms.csv")

# Display first few rows
print(data.head())

# ---------------------------------------
# 3. Check for missing values
# ---------------------------------------
print("\nMissing values in each column:")
print(data.isnull().sum())

# ---------------------------------------
# 4. Feature Engineering (Encoding)
# Convert categorical features to numeric
# ---------------------------------------
encoder = LabelEncoder()

for column in data.columns:
    data[column] = encoder.fit_transform(data[column])

# ---------------------------------------
# 5. Split features and target
# ---------------------------------------
X = data.drop('class', axis=1)
y = data['class']

# ---------------------------------------
# 6. Train-Test Split
# ---------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------
# 7. Build the Classification Model
# Using Logistic Regression
# ---------------------------------------
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# ---------------------------------------
# 8. Make Predictions
# ---------------------------------------
y_pred = model.predict(X_test)

# ---------------------------------------
# 9. Evaluate the Model
# ---------------------------------------
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)
