
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib


df = pd.read_csv("BMW.csv")


categorical_cols = ['Model', 'Region', 'Color', 'Fuel_Type', 'Transmission']
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le


target_le = LabelEncoder()
df['Sales_Classification'] = target_le.fit_transform(df['Sales_Classification'])


X = df.drop('Sales_Classification', axis=1)
y = df['Sales_Classification']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


print(f" Total Records: {len(df)}")
print(f" Training Records: {len(X_train)}")
print(f" Testing Records: {len(X_test)}")


model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=target_le.classes_)

print("\n Model Evaluation:")
print(f"Accuracy: {accuracy:.2f}")
print("Classification Report:\n", report)


joblib.dump(model, "bmw_sales_model.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")
joblib.dump(target_le, "target_encoder.pkl")

print(" Model and encoders saved successfully.")
