import joblib
import pandas as pd


# Load trained model
model = joblib.load("models/best_model.pkl")


def predict_performance(
    hours,
    previous_score,
    activities,
    sleep,
    papers
):

    student_data = pd.DataFrame([{

        "Hours Studied": hours,

        "Previous Scores": previous_score,

        "Extracurricular Activities": activities,

        "Sleep Hours": sleep,

        "Sample Question Papers Practiced": papers

    }])

    prediction = model.predict(student_data)[0]

    # Restrict displayed score to 0–100
    prediction = max(0, min(100, prediction))

    return round(float(prediction), 2)


if __name__ == "__main__":

    result = predict_performance(
        hours=6,
        previous_score=75,
        activities="Yes",
        sleep=7,
        papers=5
    )

    print("Predicted Performance:", result)
    
    
    