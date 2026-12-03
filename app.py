import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Student Performance Intelligence System",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_performance_v2.csv"
MODEL_PATH = BASE_DIR / "student_performance_model.pkl"

FEATURES = [
    "Attendance",
    "Physics_Internal_Marks",
    "Chemistry_Internal_Marks",
    "Mathematics_Internal_Marks",
    "Hindi_Internal_Marks",
    "English_Internal_Marks",
    "Previous_Average_Marks",
    "Assignment_Scores",
    "Daily_Study_Hours",
    "Screen_Time",
    "Daily_Rest_Hours"
]

SUBJECTS = [
    "Physics_Internal_Marks",
    "Chemistry_Internal_Marks",
    "Mathematics_Internal_Marks",
    "Hindi_Internal_Marks",
    "English_Internal_Marks"
]

# -----------------------------
# Load files
# -----------------------------
@st.cache_data
def load_data(path):
    data = pd.read_csv(path, skiprows=1)
    return data

@st.cache_resource
def load_model(path):
    return joblib.load(path)

st.title("🎓 Student Performance Intelligence System")
st.caption("Explore academic patterns, identify students who may need support, and predict final examination scores.")

if not DATA_PATH.exists():
    st.error(f"Dataset file not found: {DATA_PATH.name}. Keep it in the same folder as app.py.")
    st.stop()

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH.name}. Keep it in the same folder as app.py.")
    st.stop()

try:
    df = load_data(DATA_PATH)
    model = load_model(MODEL_PATH)
except Exception as error:
    st.error(f"Could not load the dataset or model: {error}")
    st.stop()

required_columns = FEATURES + [
    "Student_ID", "Student_Class_Section", "Academic_Level", "Final_Score"
]
missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    st.error("The dataset is missing these required columns: " + ", ".join(missing_columns))
    st.stop()

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Dashboard Overview",
        "Performance Analytics",
        "Subject Analysis",
        "Top Performers",
        "Improvement Analysis",
        "ML Score Prediction"
    ]
)
st.sidebar.divider()
st.sidebar.caption("Dataset: AI-generated synthetic student data")
st.sidebar.caption(f"Records loaded: {len(df):,}")

# -----------------------------
# Shared values
# -----------------------------
mean_score = df["Final_Score"].mean()
mean_attendance = df["Attendance"].mean()
support_threshold = df["Final_Score"].quantile(0.25)
support_group = df[df["Final_Score"] <= support_threshold].copy()
top_students = df.nlargest(10, "Final_Score").copy()

# -----------------------------
# Page 1: Overview
# -----------------------------
if page == "Dashboard Overview":
    st.header("Dashboard Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students", f"{len(df):,}")
    c2.metric("Average Final Score", f"{mean_score:.2f}")
    c3.metric("Average Attendance", f"{mean_attendance:.2f}%")
    c4.metric("Students Needing Support", f"{len(support_group):,}")

    st.subheader("Dataset Snapshot")
    left, right = st.columns(2)
    with left:
        st.write("**Students by Academic Level**")
        level_counts = df["Academic_Level"].value_counts()
        st.bar_chart(level_counts)
    with right:
        st.write("**Average Final Score by Academic Level**")
        level_scores = df.groupby("Academic_Level")["Final_Score"].mean().sort_values(ascending=False)
        st.bar_chart(level_scores)

    st.subheader("Final Score Distribution")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(df["Final_Score"], bins=20, edgecolor="black")
    ax.set_xlabel("Final Score")
    ax.set_ylabel("Number of Students")
    ax.set_title("Distribution of Final Scores")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

# -----------------------------
# Page 2: Performance analytics
# -----------------------------
elif page == "Performance Analytics":
    st.header("Performance Analytics")
    st.write("Explore relationships between student characteristics and final examination scores.")

    selected_feature = st.selectbox(
        "Choose a factor to compare with Final Score",
        FEATURES
    )

    correlation = df[selected_feature].corr(df["Final_Score"])
    st.metric(f"Correlation: {selected_feature} vs Final Score", f"{correlation:.3f}")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.scatter(df[selected_feature], df["Final_Score"], alpha=0.65)
    ax.set_xlabel(selected_feature)
    ax.set_ylabel("Final Score")
    ax.set_title(f"{selected_feature} vs Final Score")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation with Final Score")
    correlations = df[FEATURES + ["Final_Score"]].corr(numeric_only=True)["Final_Score"].drop("Final_Score")
    correlations = correlations.sort_values(ascending=False)
    st.dataframe(
        correlations.rename("Correlation").to_frame().round(3),
        use_container_width=True
    )

# -----------------------------
# Page 3: Subject analysis
# -----------------------------
elif page == "Subject Analysis":
    st.header("Subject-wise Analysis")
    subject_means = df[SUBJECTS].mean().sort_values(ascending=False)
    highest_subject = subject_means.idxmax()
    lowest_subject = subject_means.idxmin()

    c1, c2 = st.columns(2)
    c1.metric("Highest Average Subject", highest_subject.replace("_Internal_Marks", ""), f"{subject_means.max():.2f}")
    c2.metric("Lowest Average Subject", lowest_subject.replace("_Internal_Marks", ""), f"{subject_means.min():.2f}")

    st.subheader("Average Marks Across Five Subjects")
    st.bar_chart(subject_means)

    st.subheader("Subject Average Table")
    st.dataframe(subject_means.rename("Average Marks").to_frame().round(2), use_container_width=True)

    st.info(
        "In this dataset, Hindi has the highest average and Mathematics has the lowest average. "
        "These are descriptive findings and do not by themselves prove that one subject is easier or harder."
    )

# -----------------------------
# Page 4: Top performers
# -----------------------------
elif page == "Top Performers":
    st.header("Top 10 Performing Students")
    display_columns = ["Student_ID", "Academic_Level", "Student_Class_Section", "Final_Score"]
    st.dataframe(
        top_students[display_columns].reset_index(drop=True),
        use_container_width=True
    )

    st.subheader("Top 10 Scores")
    chart_data = top_students.set_index("Student_ID")["Final_Score"]
    st.bar_chart(chart_data)

    top_average = top_students[FEATURES].mean()
    overall_average = df[FEATURES].mean()
    comparison = pd.DataFrame({
        "Top 10 Average": top_average,
        "Overall Average": overall_average,
        "Difference": top_average - overall_average
    }).sort_values("Difference", ascending=False)

    st.subheader("Top 10 vs Overall Student Averages")
    st.dataframe(comparison.round(2), use_container_width=True)
    st.caption("Differences describe how the Top 10 group compares with the full dataset; they do not establish causation.")

# -----------------------------
# Page 5: Improvement analysis
# -----------------------------
elif page == "Improvement Analysis":
    st.header("Students Needing Academic Support")
    st.write(
        "The dashboard uses the 25th percentile of Final Score as a project screening threshold. "
        "This is not an official pass/fail rule."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Support Threshold", f"{support_threshold:.2f}")
    c2.metric("Students Identified", f"{len(support_group)}")
    c3.metric("Share of Dataset", f"{len(support_group) / len(df) * 100:.1f}%")

    st.subheader("Students in the Support Group")
    st.dataframe(
        support_group[["Student_ID", "Academic_Level", "Student_Class_Section", "Final_Score"]]
        .sort_values("Final_Score")
        .reset_index(drop=True),
        use_container_width=True
    )

    st.subheader("Subject-wise Comparison")
    subject_comparison = pd.DataFrame({
        "Support Group Average": support_group[SUBJECTS].mean(),
        "Overall Average": df[SUBJECTS].mean()
    })
    subject_comparison["Difference"] = (
        subject_comparison["Support Group Average"] - subject_comparison["Overall Average"]
    )
    st.dataframe(subject_comparison.round(2), use_container_width=True)
    st.bar_chart(subject_comparison[["Support Group Average", "Overall Average"]])

    weakest = subject_comparison["Support Group Average"].idxmin()
    st.info(
        f"The lowest average subject in the support group is "
        f"{weakest.replace('_Internal_Marks', '')} "
        f"({subject_comparison.loc[weakest, 'Support Group Average']:.2f})."
    )

# -----------------------------
# Page 6: ML prediction
# -----------------------------
elif page == "ML Score Prediction":
    st.header("Predict a Student's Final Score")
    st.write(
        "Enter the student's academic and daily routine details. "
        "The saved Ridge Regression pipeline will predict the Final Score."
    )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            attendance = st.number_input("Attendance (%)", min_value=0.0, max_value=100.0, value=80.0, step=1.0)
            physics = st.number_input("Physics Internal Marks", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
            chemistry = st.number_input("Chemistry Internal Marks", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
            mathematics = st.number_input("Mathematics Internal Marks", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
            hindi = st.number_input("Hindi Internal Marks", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
            english = st.number_input("English Internal Marks", min_value=0.0, max_value=100.0, value=60.0, step=1.0)

        with col2:
            previous_average = st.number_input("Previous Average Marks", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
            assignment = st.number_input("Assignment Scores", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
            study_hours = st.number_input("Daily Study Hours", min_value=0.0, max_value=16.0, value=4.0, step=0.5)
            screen_time = st.number_input("Screen Time (hours)", min_value=0.0, max_value=16.0, value=4.0, step=0.5)
            rest_hours = st.number_input("Daily Rest Hours", min_value=0.0, max_value=16.0, value=7.0, step=0.5)

        submitted = st.form_submit_button("Predict Final Score", type="primary")

    if submitted:
        input_data = pd.DataFrame([{
            "Attendance": attendance,
            "Physics_Internal_Marks": physics,
            "Chemistry_Internal_Marks": chemistry,
            "Mathematics_Internal_Marks": mathematics,
            "Hindi_Internal_Marks": hindi,
            "English_Internal_Marks": english,
            "Previous_Average_Marks": previous_average,
            "Assignment_Scores": assignment,
            "Daily_Study_Hours": study_hours,
            "Screen_Time": screen_time,
            "Daily_Rest_Hours": rest_hours
        }], columns=FEATURES)

        try:
            predicted_score = float(model.predict(input_data)[0])
            predicted_score = float(np.clip(predicted_score, 0, 100))
            st.success(f"Predicted Final Score: {predicted_score:.2f} / 100")
            st.caption(
                "This is an ML estimate based on patterns in the synthetic training dataset, "
                "not a guaranteed examination result."
            )
        except Exception as error:
            st.error(f"Prediction failed: {error}")

st.sidebar.divider()
st.sidebar.caption("Student Performance Intelligence System | Ridge Regression")
