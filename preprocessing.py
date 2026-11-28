import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def load_data():

    # Load dataset
    df = pd.read_csv("data/Student_Performance.csv")

    # Remove records with missing target
    df = df.dropna(subset=["Performance Index"])

    # Independent variables
    X = df.drop("Performance Index", axis=1)

    # Dependent variable
    y = df["Performance Index"]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


def create_preprocessor():

    numeric_features = [
        "Hours Studied",
        "Previous Scores",
        "Sleep Hours",
        "Sample Question Papers Practiced"
    ]

    categorical_features = [
        "Extracurricular Activities"
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            drop="if_binary"
        ))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    return preprocessor


if __name__ == "__main__":

    X_train, X_test, y_train, y_test = load_data()

    print("Training Data:", X_train.shape)
    print("Testing Data:", X_test.shape)

    print("\nPreprocessing Setup Successful!")