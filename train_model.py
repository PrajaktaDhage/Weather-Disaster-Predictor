import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load your dataset
data = pd.read_csv('weather_data.csv')

print("✅ Column Names:")
print(data.columns.tolist())
print("\nSample Data:")
print(data.head())

# Add a temporary 'Flood' label (assumes flood if precipitation > 20 mm)
data['Flood'] = data['Precipitation_mm'].apply(lambda x: 1 if x > 20 else 0)

# Select input features and target
X = data[['Precipitation_mm', 'Temperature_C', 'Humidity_pct']]
y = data['Flood']

# Handle any missing values
X.fillna(0, inplace=True)

# Split and train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")

# Save model
joblib.dump(model, 'flood_model.pkl')
print("✅ Model saved as flood_model.pkl")
