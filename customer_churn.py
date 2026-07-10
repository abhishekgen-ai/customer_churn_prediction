# ==========================
# Customer Churn Prediction
# ==========================

# Import Libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv("customer_churn.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

# ==========================
# Encode Categorical Columns
# ==========================
gender_encoder = LabelEncoder()
contract_encoder = LabelEncoder()

df["Gender"] = gender_encoder.fit_transform(df["Gender"])
df["Contract"] = contract_encoder.fit_transform(df["Contract"])

# ==========================
# Features and Target
# ==========================
X = df.drop("Churn", axis=1)
y = df["Churn"]

# ==========================
# Train Test Split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Create Model
# ==========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# ==========================
# Train Model
# ==========================
model.fit(X_train, y_train)

# ==========================
# Prediction
# ==========================
prediction = model.predict(X_test)

# ==========================
# Evaluation
# ==========================
print("\nAccuracy:", accuracy_score(y_test, prediction))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, prediction))

print("\nClassification Report:")
print(classification_report(y_test, prediction))

# ==========================
# User Prediction
# ==========================
print("\nEnter Customer Details")

age = int(input("Age: "))

gender = input("Gender (Male/Female): ").strip().title()
gender = gender_encoder.transform([gender])[0]

tenure = int(input("Tenure: "))
monthly_charges = float(input("Monthly Charges: "))

contract = input("Contract (Monthly/Yearly): ").strip().title()
contract = contract_encoder.transform([contract])[0]

new_customer = [[
    age,
    gender,
    tenure,
    monthly_charges,
    contract
]]

# ==========================
# Predict New Customer
# ==========================
result = model.predict(new_customer)

if result[0] == 1:
    print("\nPrediction: Customer Will Churn")
else:
    print("\nPrediction: Customer Will Stay")