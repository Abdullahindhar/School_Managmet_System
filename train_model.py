import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load student data
data = pd.read_csv("students.csv")

# Features and target
X = data[["attendance","last_month_paid","total_due","fine"]]
y = data["defaulter"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save trained model
joblib.dump(model, "fee_defaulter_model.pkl")

print("✅ Fee Defaulter Model Trained & Saved")
