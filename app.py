import pandas as pd
import numpy as np
import joblib
import os

# Load model
if not os.path.exists("fee_defaulter_model.pkl"):
    print("❌ Model not found! Run train_model.py first.")
    exit()

model = joblib.load("fee_defaulter_model.pkl")

CSV_FILE = "students.csv"

def load_data():
    if os.path.exists(CSV_FILE):
        return pd.read_csv(CSV_FILE)
    else:
        df = pd.DataFrame(columns=["id","name","attendance","last_month_paid","total_due","fine","defaulter"])
        df.to_csv(CSV_FILE, index=False)
        return df

def save_data(df):
    df.to_csv(CSV_FILE, index=False)

def add_student():
    df = load_data()
    student_id = df["id"].max() + 1 if len(df) > 0 else 1
    name = input("Enter student name: ")
    attendance = float(input("Enter attendance %: "))
    last_month_paid = int(input("Last month paid? (1=Yes,0=No): "))
    total_due = float(input("Total due fee: "))
    fine = float(input("Fine amount: "))

    # Predict defaulter
    data = np.array([[attendance,last_month_paid,total_due,fine]])
    defaulter = int(model.predict(data)[0])

    # Append to dataframe
    df = pd.concat([df, pd.DataFrame([{
        "id": student_id,
        "name": name,
        "attendance": attendance,
        "last_month_paid": last_month_paid,
        "total_due": total_due,
        "fine": fine,
        "defaulter": defaulter
    }])], ignore_index=True)

    save_data(df)
    print(f"✅ Student {name} added. Defaulter Prediction: {'Yes' if defaulter==1 else 'No'}")

def view_students():
    df = load_data()
    if len(df) == 0:
        print("No students found!")
    else:
        print(df[["id","name","attendance","last_month_paid","total_due","fine","defaulter"]])

def predict_student():
    attendance = float(input("Enter attendance %: "))
    last_month_paid = int(input("Last month paid? (1=Yes,0=No): "))
    total_due = float(input("Total due fee: "))
    fine = float(input("Fine amount: "))

    data = np.array([[attendance,last_month_paid,total_due,fine]])
    prediction = model.predict(data)[0]

    print("\n🔍 Prediction Result:")
    if prediction == 1:
        print("⚠️ Likely a FEE DEFAULTER")
    else:
        print("✅ Likely to PAY ON TIME")

def main():
    while True:
        print("\n🏫 Smart Fee Management System")
        print("1. Add Student")
        print("2. View Students")
        print("3. Predict Defaulter for New Student")
        print("4. Exit")

        choice = input("Enter choice: ")
        if choice == "1":
            add_student()
        elif choice == "2":
            view_students()
        elif choice == "3":
            predict_student()
        elif choice == "4":
            print("Exiting... Goodbye!")
            break
        else:
            print("❌ Invalid choice!")

if __name__ == "__main__":
    main()
