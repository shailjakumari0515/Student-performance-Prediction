import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing import load_data, create_preprocessor


# Step 1: Load training and testing data
X_train, X_test, y_train, y_test = load_data()


# Step 2: Define models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=10,
        random_state=42
    )
}


# Step 3: Compare models using cross-validation
results = []

best_model = None
best_model_name = None
best_mae = float("inf")


for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessing", create_preprocessor()),
        ("model", model)
    ])

    # Cross-validation on training data
    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="neg_mean_absolute_error"
    )

    cv_mae = -scores.mean()

    results.append({
        "Model": name,
        "CV MAE": cv_mae
    })

    print("Cross-validation MAE:", cv_mae)

    if cv_mae < best_mae:

        best_mae = cv_mae
        best_model = pipeline
        best_model_name = name


# Step 4: Train the selected model
best_model.fit(X_train, y_train)


# Step 5: Predict on testing data
predictions = best_model.predict(X_test)


# Step 6: Evaluate model
mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(
    y_test,
    predictions
)


# Step 7: Display results
print("\nModel Comparison:")
print(pd.DataFrame(results))

print("\nBest Model:", best_model_name)
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


# Step 8: Create output folders
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)


# Step 9: Save best model
joblib.dump(
    best_model,
    "models/best_model.pkl"
)


# Step 10: Save evaluation metrics
metrics = {
    "model": best_model_name,
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2)
}

with open("reports/metrics.json", "w") as file:

    json.dump(metrics, file, indent=4)


print("\nModel Saved Successfully!")