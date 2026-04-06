import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load data
df = pd.read_csv("C:/Users/shrih/OneDrive/Desktop/Hr analysis attrition Project/HR_analysis_no_outliers.csv")

# Clean column names
df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()

# Convert target
df["attrition"] = df["attrition"].map({"Yes": 1, "No": 0})

# Select ONLY required features
features = [
    "age",
    "monthly_income",
    "years_at_company",
    "job_satisfaction",
    "over_time"
]

X = df[features].copy()

# Convert overtime
X["over_time"] = X["over_time"].map({"Yes": 1, "No": 0})

y = df["attrition"]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))