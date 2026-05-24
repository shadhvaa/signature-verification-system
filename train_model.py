import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# Load dataset
data = pd.read_csv("signature_dataset.csv")


# Features
X = data[[
    "Contour_Count",
    "Area",
    "Perimeter"
]]


# Labels
y = data["Label"]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# Train model
model.fit(X_train, y_train)


# Predictions
y_pred = model.predict(X_test)


# Accuracy
accuracy = accuracy_score(y_test, y_pred)


# Show result
print("\nMODEL RESULTS")
print("------------------")

print("Accuracy:", accuracy)


# Show some predictions
print("\nSample Predictions:")
print("------------------")

for i in range(10):

    print(
        "Actual:",
        y_test.iloc[i],
        "| Predicted:",
        y_pred[i]
    )


input("\nPress Enter to close...")