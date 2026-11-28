import streamlit as st
import pandas as pd
import json

from predict import predict_performance


# Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)


# Website heading
st.title("🎓 Student Performance Prediction System")

st.write(
    "Predict your estimated academic performance "
    "using Machine Learning."
)


# Sidebar
st.sidebar.header("Student Information")


hours = st.sidebar.slider(
    "Study Hours",
    min_value=1,
    max_value=9,
    value=5
)


previous_score = st.sidebar.slider(
    "Previous Score",
    min_value=40,
    max_value=99,
    value=75
)


activities = st.sidebar.selectbox(
    "Extracurricular Activities",
    ["Yes", "No"]
)


sleep = st.sidebar.slider(
    "Sleep Hours",
    min_value=4,
    max_value=9,
    value=7
)


papers = st.sidebar.slider(
    "Sample Question Papers Practiced",
    min_value=0,
    max_value=9,
    value=5
)


# Prediction button
if st.sidebar.button("Predict Performance"):

    prediction = predict_performance(
        hours,
        previous_score,
        activities,
        sleep,
        papers
    )

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted Performance",
        f"{prediction}/100"
    )

    col2.metric(
        "Previous Score",
        previous_score
    )

    st.progress(prediction / 100)


    # Performance category
    if prediction >= 85:

        st.success("Excellent Performance")

    elif prediction >= 70:

        st.success("Very Good Performance")

    elif prediction >= 50:

        st.warning("Average Performance")

    else:

        st.error("Needs Improvement")


    # Improvement suggestions
    st.subheader("Improvement Suggestions")

    if hours < 4:

        st.write("📚 Consider a consistent study schedule.")

    if sleep < 7:

        st.write("😴 Maintain a healthy sleep routine.")

    if papers < 3:

        st.write("📝 Practice more sample question papers.")

    st.write("🎯 Revise important topics regularly.")


    # What-if analysis
    st.subheader("Study Hours vs Predicted Performance")

    study_hours = []
    predicted_scores = []

    for h in range(1, 10):

        score = predict_performance(
            h,
            previous_score,
            activities,
            sleep,
            papers
        )

        study_hours.append(h)
        predicted_scores.append(score)

    chart_data = pd.DataFrame({

        "Study Hours": study_hours,

        "Predicted Performance": predicted_scores

    })

    st.line_chart(
        chart_data.set_index("Study Hours")
    )


# Model performance section
st.divider()

st.subheader("Machine Learning Model Performance")

with open("reports/metrics.json") as file:

    metrics = json.load(file)

st.write("Selected Model:", metrics["model"])

c1, c2, c3 = st.columns(3)

c1.metric("MAE", round(metrics["MAE"], 3))

c2.metric("RMSE", round(metrics["RMSE"], 3))

c3.metric("R2 Score", round(metrics["R2"], 3))


st.caption(
    "Educational project trained on synthetic data. "
    "Predictions and suggestions are not guaranteed outcomes."
)