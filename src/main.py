import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------
# Setup safe file paths (works regardless of how/where
# you run this script from)
# ----------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "Crop_recommendation.csv")
VISUALS_DIR = os.path.join(BASE_DIR, "..", "outputs", "visuals")
MODELS_DIR = os.path.join(BASE_DIR, "..", "outputs", "models")

# ----------------------------------------------------
# Step 1: Load the dataset
# ----------------------------------------------------
df = pd.read_csv(DATA_PATH)

# Check first 5 rows
print(df.head())

# Check shape (rows, columns)
print("Shape of dataset:", df.shape)

# Check column names
print("Columns:", df.columns.tolist())

# ----------------------------------------------------
# Step 2: Explore the data
# ----------------------------------------------------

# Check data types and missing values
print("\n--- Data Info ---")
print(df.info())

# Check for missing values specifically
print("\n--- Missing Values ---")
print(df.isnull().sum())

# Basic statistics of numeric columns
print("\n--- Statistical Summary ---")
print(df.describe())

# Check how many unique crops we have
print("\n--- Unique Crops ---")
print(df['label'].unique())
print("Total crops:", df['label'].nunique())

# ----------------------------------------------------
# Step 3: Visualize the data
# ----------------------------------------------------

# 1. Count plot - how many samples per crop
plt.figure(figsize=(12, 6))
sns.countplot(data=df, x='label')
plt.xticks(rotation=90)
plt.title("Number of Samples per Crop")
plt.tight_layout()
plt.savefig(os.path.join(VISUALS_DIR, "crop_count.png"))
print("Saved crop_count.png")
plt.show()
plt.close()

# 2. Correlation heatmap - relationship between numeric features
plt.figure(figsize=(8, 6))
numeric_df = df.drop('label', axis=1)
sns.heatmap(numeric_df.corr(), annot=True, cmap='YlGnBu')
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(VISUALS_DIR, "correlation_heatmap.png"))
print("Saved correlation_heatmap.png")
plt.show()
plt.close()

# ----------------------------------------------------
# Step 3.5: Feature Engineering
# ----------------------------------------------------

# 1. Total soil nutrients - combines N, P, K into one signal
df['NPK_sum'] = df['N'] + df['P'] + df['K']

# 2. Temperature-to-humidity ratio - captures climate "dryness"
df['temp_humidity_ratio'] = df['temperature'] / df['humidity']

# 3. Moisture index - combines rainfall and humidity into one feature
df['moisture_index'] = df['rainfall'] * (df['humidity'] / 100)

print("\n--- New Engineered Features ---")
print(df[['NPK_sum', 'temp_humidity_ratio', 'moisture_index']].head())
print("\nUpdated shape:", df.shape)

# ----------------------------------------------------
# Step 4: Prepare data for Machine Learning
# ----------------------------------------------------
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Separate features (X) and target (y)
X = df.drop('label', axis=1)   # everything except the crop name
y = df['label']                 # only the crop name

# Convert crop names (text) into numbers
# e.g. 'rice' -> 0, 'maize' -> 1, etc.
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
print("Classes:", le.classes_)

# Scale the features so they're all on a similar range
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------------------------------
# Step 5: Train our first model - Logistic Regression
# ----------------------------------------------------
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Create the model
lr_model = LogisticRegression(max_iter=1000)

# Train it on SCALED training data
lr_model.fit(X_train_scaled, y_train)

# Predict on SCALED test data
y_pred_lr = lr_model.predict(X_test_scaled)

# Check how well it performed
print("\n--- Logistic Regression Results ---")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Precision:", precision_score(y_test, y_pred_lr, average='weighted'))
print("Recall:", recall_score(y_test, y_pred_lr, average='weighted'))
print("F1 Score:", f1_score(y_test, y_pred_lr, average='weighted'))

# ----------------------------------------------------
# Step 6: Train remaining 5 models
# ----------------------------------------------------
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Dictionary to store all models
models = {
    "Logistic Regression": lr_model,  # already trained
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB()
}

# Dictionary to store results
results = {}

# Train and evaluate each model
for name, model in models.items():
    if name != "Logistic Regression":   # already trained above
        model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    results[name] = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1
    }

    print(f"\n--- {name} Results ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1 Score: {f1:.4f}")

# ----------------------------------------------------
# Step 7: Visualize model comparison
# ----------------------------------------------------

# Convert results dictionary into a DataFrame for easy plotting
results_df = pd.DataFrame(results).T  # .T flips rows/columns
print("\n--- Final Comparison Table ---")
print(results_df)

# Bar chart comparing all models on Accuracy
plt.figure(figsize=(10, 6))
results_df['Accuracy'].sort_values().plot(kind='barh', color='seagreen')
plt.title("Model Comparison - Accuracy")
plt.xlabel("Accuracy")
plt.tight_layout()
plt.savefig(os.path.join(VISUALS_DIR, "model_comparison.png"))
print("Saved model_comparison.png")
plt.show()
plt.close()

# Confusion Matrix for the BEST model (Random Forest)
# Automatically pick the model with the highest Accuracy
best_model_name = results_df['Accuracy'].idxmax()
best_model = models[best_model_name]
print(f"\nBest performing model: {best_model_name}")

y_pred_best = best_model.predict(X_test_scaled)

cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(VISUALS_DIR, f"confusion_matrix_{best_model_name.lower().replace(' ', '_')}.png"))
print(f"Saved confusion_matrix_{best_model_name.lower().replace(' ', '_')}.png")
plt.show()
plt.close()

# ----------------------------------------------------
# Step 8: Save the best model + scaler + label encoder
# ----------------------------------------------------
import joblib

# Save the trained model (whichever model performed best)
joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))

# Save the scaler too - we'll need it to scale any NEW data the same way
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

# Save the label encoder - we'll need it to convert predictions back to crop names
joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))

print(f"\n{best_model_name} model, scaler, and label encoder saved successfully in outputs/models/")