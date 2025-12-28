import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown(
    """
    <h1 style='text-align:center;'>🎓 Student Performance Analysis & AI Prediction</h1>
    <p style='text-align:center; font-size:18px;'>
    Understand student performance and predict exam scores using Machine Learning
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
data = pd.read_csv("StudentPerformanceFactors.csv")

# -------------------------------------------------
# SIDEBAR FILTERS (EDA)
# -------------------------------------------------
st.sidebar.title("🎛️ Explore Students")

gender = st.sidebar.selectbox(
    "👤 Gender",
    ["All"] + list(data["Gender"].unique())
)

school = st.sidebar.selectbox(
    "🏫 School Type",
    ["All"] + list(data["School_Type"].unique())
)

motivation = st.sidebar.selectbox(
    "🔥 Motivation Level",
    ["All"] + list(data["Motivation_Level"].unique())
)

filtered = data.copy()

if gender != "All":
    filtered = filtered[filtered["Gender"] == gender]

if school != "All":
    filtered = filtered[filtered["School_Type"] == school]

if motivation != "All":
    filtered = filtered[filtered["Motivation_Level"] == motivation]

# -------------------------------------------------
# KPI SUMMARY
# -------------------------------------------------
st.subheader("📊 Quick Overview")

c1, c2, c3 = st.columns(3)

c1.metric("👥 Students", len(filtered))
c2.metric("📈 Avg Exam Score", round(filtered["Exam_Score"].mean(), 2))
c3.metric("⏱️ Avg Study Hours", round(filtered["Hours_Studied"].mean(), 2))

st.info("💡 Hover over charts to see exact values. Zoom and pan are supported.")

# -------------------------------------------------
# INTERACTIVE VISUALS
# -------------------------------------------------
st.subheader("📈 Exam Score Distribution")

fig1 = px.histogram(
    filtered,
    x="Exam_Score",
    nbins=20,
    color_discrete_sequence=["#636EFA"]
)
st.plotly_chart(fig1, use_container_width=True)

st.subheader("📚 Study Hours vs Exam Score")

fig2 = px.scatter(
    filtered,
    x="Hours_Studied",
    y="Exam_Score",
    color="Motivation_Level",
    size="Attendance",
    hover_data=["Sleep_Hours", "Previous_Scores"],
)
st.plotly_chart(fig2, use_container_width=True)

st.subheader("🎯 Motivation Level Impact")

fig3 = px.box(
    filtered,
    x="Motivation_Level",
    y="Exam_Score",
    color="Motivation_Level"
)
st.plotly_chart(fig3, use_container_width=True)

# -------------------------------------------------
# MACHINE LEARNING — GRADIENT BOOSTING (TUNED)
# -------------------------------------------------
st.divider()
st.header("🤖 AI Exam Score Predictor")



features = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity"
]

X = data[features]
y = data["Exam_Score"]

# Train-test split (final evaluation)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Base model
gbr = GradientBoostingRegressor(random_state=42)

# Hyperparameter grid
param_grid = {
    "n_estimators": [200, 300],
    "learning_rate": [0.03, 0.05],
    "max_depth": [3, 4],
    "subsample": [0.8, 0.9]
}

# GridSearch with 5-fold CV
grid_search = GridSearchCV(
    estimator=gbr,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

# Evaluation
y_pred = best_model.predict(X_test)
r2 = r2_score(y_test, y_pred)

st.metric("📈 Model Accuracy (R² on Test Data)", round(r2, 2))

st.write("✅ Best Model Parameters:")
st.json(grid_search.best_params_)

# -------------------------------------------------
# USER INPUT FOR PREDICTION
# -------------------------------------------------
st.subheader("🎯 Predict a Student's Exam Score")

st.write("Adjust the sliders below to see how the predicted score changes:")

col1, col2 = st.columns(2)

with col1:
    hours = st.slider("📚 Hours Studied per Day", 0, 12, 6)
    attendance = st.slider("🗓️ Attendance (%)", 50, 100, 80)
    sleep = st.slider("😴 Sleep Hours per Day", 4, 10, 7)

with col2:
    previous = st.slider("📝 Previous Exam Score", 0, 100, 65)
    tutoring = st.slider("👨‍🏫 Tutoring Sessions / Month", 0, 10, 2)
    activity = st.slider("🏃 Physical Activity (hrs/week)", 0, 10, 3)

input_df = pd.DataFrame([[
    hours, attendance, sleep, previous, tutoring, activity
]], columns=features)

prediction = best_model.predict(input_df)[0]

st.success(f"🎓 **Predicted Exam Score: {prediction:.2f}**")

st.caption("⚠️ Predictions are based on historical data and should be used as guidance.")

# -------------------------------------------------
# FEATURE IMPORTANCE
# -------------------------------------------------
st.subheader("🔍 What Factors Matter Most?")

importance_df = pd.DataFrame({
    "Factor": features,
    "Importance": best_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

fig4 = px.bar(
    importance_df,
    x="Importance",
    y="Factor",
    orientation="h",
    color="Importance",
    color_continuous_scale="Viridis",
    title="Feature Importance (Gradient Boosting)"
)

st.plotly_chart(fig4, use_container_width=True)
