# ==========================================
# Iris Flower Classification
# ==========================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("="*50)
print("Loading Dataset...")
print("="*50)

# Load dataset
df = pd.read_csv(r"C:\Users\Dell\Downloads\Iris (2).csv")

# Display first rows
print("\nFirst 5 Rows:")
print(df.head())

# Display columns
print("\nColumns in Dataset:")
print(df.columns)

# Remove Id column if present
if 'Id' in df.columns:
    df.drop('Id', axis=1, inplace=True)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Species distribution
print("\nSpecies Distribution:")
print(df['Species'].value_counts())

# Pairplot
sns.pairplot(df, hue='Species')
plt.show()

# Encode Species column
le = LabelEncoder()
df['Species'] = le.fit_transform(df['Species'])

# Features and Target
X = df.drop('Species', axis=1)
y = df['Species']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "="*50)
print("Model Performance")
print("="*50)

print(f"Accuracy: {accuracy*100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=le.classes_
))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=le.classes_,
    yticklabels=le.classes_
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Feature Importance
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(7,5))
sns.barplot(
    data=importance,
    x='Importance',
    y='Feature'
)

plt.title("Feature Importance")
plt.show()

# Test with new flower
sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample)

print("\nPredicted Species:")
print(le.inverse_transform(prediction)[0])

print("\nProgram Completed Successfully!")