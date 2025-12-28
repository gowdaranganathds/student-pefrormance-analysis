import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import numpy as np

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI/UX - Works in both light and dark mode
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .stMetric label {
        color: white !important;
        font-weight: 600;
    }
    .stMetric [data-testid="stMetricValue"] {
        color: white;
        font-size: 2rem;
    }
    .info-box {
        background: rgba(14, 165, 233, 0.15);
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #0ea5e9;
        margin: 10px 0;
        color: inherit;
    }
    .success-box {
        background: rgba(16, 185, 129, 0.15);
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #10b981;
        margin: 20px 0;
        color: inherit;
    }
    .warning-box {
        background: rgba(245, 158, 11, 0.15);
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #f59e0b;
        margin: 20px 0;
        color: inherit;
    }
    .prediction-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        color: white;
        font-size: 2rem;
        font-weight: bold;
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
    }
    /* Ensure text is readable in both modes */
    .chart-description {
        opacity: 0.9;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown("""
    <div style='text-align:center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; margin-bottom: 20px;'>
        <h1 style='color: white; margin: 0;'>🎓 Student Performance Intelligence Hub</h1>
        <p style='color: white; font-size: 18px; margin: 10px 0 0 0;'>
            Discover what drives academic success with AI-powered insights
        </p>
    </div>
""", unsafe_allow_html=True)

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("StudentPerformanceFactors.csv")

data = load_data()

# -------------------------------------------------
# SIDEBAR FILTERS
# -------------------------------------------------
st.sidebar.markdown("### 🎛️ Filter Students")
st.sidebar.markdown("*Select criteria to explore specific student groups*")

gender = st.sidebar.selectbox(
    "👤 Gender",
    ["All"] + list(data["Gender"].unique()),
    help="Filter students by gender"
)

school = st.sidebar.selectbox(
    "🏫 School Type",
    ["All"] + list(data["School_Type"].unique()),
    help="Public or Private school students"
)

motivation = st.sidebar.selectbox(
    "🔥 Motivation Level",
    ["All"] + list(data["Motivation_Level"].unique()),
    help="Student's self-reported motivation"
)

st.sidebar.divider()
st.sidebar.markdown("### 📊 Score Range Filter")
score_range = st.sidebar.slider(
    "Exam Score Range",
    int(data["Exam_Score"].min()),
    int(data["Exam_Score"].max()),
    (int(data["Exam_Score"].min()), int(data["Exam_Score"].max())),
    help="Filter students by their exam scores"
)

# Apply filters
filtered = data.copy()

if gender != "All":
    filtered = filtered[filtered["Gender"] == gender]
if school != "All":
    filtered = filtered[filtered["School_Type"] == school]
if motivation != "All":
    filtered = filtered[filtered["Motivation_Level"] == motivation]

filtered = filtered[(filtered["Exam_Score"] >= score_range[0]) & 
                   (filtered["Exam_Score"] <= score_range[1])]

st.sidebar.markdown(f"**Showing {len(filtered)} of {len(data)} students**")

# -------------------------------------------------
# KPI CARDS WITH ENHANCED VISUALS
# -------------------------------------------------
st.markdown("### 📊 Quick Statistics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "👥 Total Students",
        len(filtered),
        delta=f"{len(filtered) - len(data)} from all" if len(filtered) != len(data) else None
    )

with col2:
    avg_score = filtered["Exam_Score"].mean()
    st.metric(
        "📈 Avg Score",
        f"{avg_score:.1f}",
        delta=f"{avg_score - data['Exam_Score'].mean():.1f}" if len(filtered) != len(data) else None
    )

with col3:
    avg_hours = filtered["Hours_Studied"].mean()
    st.metric(
        "⏱️ Study Hours/Day",
        f"{avg_hours:.1f}h",
        delta=f"{avg_hours - data['Hours_Studied'].mean():.1f}h" if len(filtered) != len(data) else None
    )

with col4:
    avg_attendance = filtered["Attendance"].mean()
    st.metric(
        "🗓️ Attendance",
        f"{avg_attendance:.0f}%",
        delta=f"{avg_attendance - data['Attendance'].mean():.0f}%" if len(filtered) != len(data) else None
    )

st.markdown("""
    <div class='info-box'>
        💡 <b>Pro Tip:</b> Hover over any chart to see detailed information. Use filters on the left to explore different student groups!
    </div>
""", unsafe_allow_html=True)

# Add feature highlights before tabs
st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
        <div style='background: linear-gradient(135deg, rgba(102, 126, 234, 0.15) 0%, rgba(118, 75, 162, 0.15) 100%);
                    padding: 20px; border-radius: 12px; text-align: center; height: 180px;
                    border: 2px solid rgba(102, 126, 234, 0.3); cursor: pointer;
                    transition: all 0.3s ease;'>
            <div style='font-size: 3rem; margin-bottom: 10px;'>📈</div>
            <h3 style='margin: 10px 0;'>Performance Analysis</h3>
            <p style='opacity: 0.8; font-size: 0.9rem;'>Visualize score distributions, study patterns & motivation impact</p>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
        <div style='background: linear-gradient(135deg, rgba(240, 147, 251, 0.15) 0%, rgba(245, 87, 108, 0.15) 100%);
                    padding: 20px; border-radius: 12px; text-align: center; height: 180px;
                    border: 2px solid rgba(240, 147, 251, 0.3); cursor: pointer;
                    transition: all 0.3s ease;'>
            <div style='font-size: 3rem; margin-bottom: 10px;'>🤖</div>
            <h3 style='margin: 10px 0;'>AI Predictions</h3>
            <p style='opacity: 0.8; font-size: 0.9rem;'>Get personalized score predictions & improvement recommendations</p>
        </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
        <div style='background: linear-gradient(135deg, rgba(6, 182, 212, 0.15) 0%, rgba(59, 130, 246, 0.15) 100%);
                    padding: 20px; border-radius: 12px; text-align: center; height: 180px;
                    border: 2px solid rgba(6, 182, 212, 0.3); cursor: pointer;
                    transition: all 0.3s ease;'>
            <div style='font-size: 3rem; margin-bottom: 10px;'>🔍</div>
            <h3 style='margin: 10px 0;'>Deep Insights</h3>
            <p style='opacity: 0.8; font-size: 0.9rem;'>Discover which factors matter most for academic success</p>
        </div>
    """, unsafe_allow_html=True)

# -------------------------------------------------
# PROMINENT SECTION NAVIGATION
# -------------------------------------------------
st.markdown("---")
st.markdown("""
    <div style='text-align: center; padding: 20px 0;'>
        <h2 style='margin-bottom: 10px;'>🚀 Explore Key Features</h2>
        <p style='font-size: 1.1rem; opacity: 0.8;'>Click on any tab below to discover powerful insights</p>
    </div>
""", unsafe_allow_html=True)

# Create prominent tabs with custom styling
st.markdown("""
    <style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: linear-gradient(90deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
        padding: 10px;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 70px;
        padding: 0px 24px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 8px;
        color: white;
        font-weight: 600;
        font-size: 1.1rem;
        border: none;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%) !important;
        box-shadow: 0 4px 12px rgba(240, 147, 251, 0.5);
    }
    </style>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "📈 Performance Analysis",
    "🤖 AI Predictions", 
    "🔍 Deep Insights"
])

with tab1:
    # Header banner for this section
    st.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 25px; border-radius: 12px; margin-bottom: 25px; text-align: center;'>
            <h2 style='color: white; margin: 0;'>📈 Student Performance Analysis</h2>
            <p style='color: white; opacity: 0.9; margin: 10px 0 0 0; font-size: 1.1rem;'>
                Discover patterns and trends in student academic performance
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📊 Exam Score Distribution")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig1 = px.histogram(
            filtered,
            x="Exam_Score",
            nbins=25,
            title="How are exam scores distributed?",
            labels={"Exam_Score": "Exam Score", "count": "Number of Students"},
            color_discrete_sequence=["#8b5cf6"],
            marginal="box"
        )
        fig1.update_traces(
            hovertemplate="<b>Score Range:</b> %{x}<br><b>Students:</b> %{y}<extra></extra>"
        )
        fig1.update_layout(
            showlegend=False,
            hovermode='x unified',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(size=12)
        )
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        st.markdown("#### 📝 What this shows:")
        st.markdown("""
        - **Peak**: Where most students score
        - **Spread**: How varied the scores are
        - **Box plot**: Shows median and quartiles
        """)
        st.markdown("**Current Selection:**")
        st.metric("Highest Score", f"{filtered['Exam_Score'].max():.0f}")
        st.metric("Lowest Score", f"{filtered['Exam_Score'].min():.0f}")
        st.metric("Median Score", f"{filtered['Exam_Score'].median():.0f}")
    
    st.divider()
    
    # Study Hours vs Score - Enhanced
    st.markdown("### 📚 Does studying more lead to better scores?")
    
    fig2 = px.scatter(
        filtered,
        x="Hours_Studied",
        y="Exam_Score",
        color="Motivation_Level",
        size="Attendance",
        hover_data={
            "Hours_Studied": ":.1f",
            "Exam_Score": ":.1f",
            "Attendance": ":.0f",
            "Sleep_Hours": ":.1f",
            "Previous_Scores": ":.1f",
            "Motivation_Level": True
        },
        title="Study Time vs Performance (bubble size = attendance %)",
        labels={
            "Hours_Studied": "Daily Study Hours",
            "Exam_Score": "Exam Score",
            "Motivation_Level": "Motivation"
        },
        color_discrete_map={"Low": "#ef4444", "Medium": "#f59e0b", "High": "#10b981"},
        size_max=30
    )
    fig2.update_traces(
        hovertemplate="<b>Study Hours:</b> %{x:.1f}h<br>" +
                      "<b>Exam Score:</b> %{y:.1f}<br>" +
                      "<b>Attendance:</b> %{customdata[2]:.0f}%<br>" +
                      "<b>Sleep Hours:</b> %{customdata[3]:.1f}h<br>" +
                      "<b>Previous Score:</b> %{customdata[4]:.1f}<br>" +
                      "<b>Motivation:</b> %{customdata[5]}<extra></extra>"
    )
    fig2.update_layout(hovermode='closest', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig2, use_container_width=True)
    
    st.markdown("""
        <div class='info-box'>
        🎯 <b>Reading the chart:</b> Each bubble is a student. Bigger bubbles = better attendance. 
        Colors show motivation levels. Notice any patterns?
        </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    # Motivation Impact - Enhanced Box Plot
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 🔥 How does motivation affect performance?")
        
        fig3 = px.box(
            filtered,
            x="Motivation_Level",
            y="Exam_Score",
            color="Motivation_Level",
            title="Score Distribution by Motivation Level",
            labels={"Motivation_Level": "Motivation", "Exam_Score": "Exam Score"},
            color_discrete_map={"Low": "#ef4444", "Medium": "#f59e0b", "High": "#10b981"},
            points="all"
        )
        fig3.update_traces(
            hovertemplate="<b>Motivation:</b> %{x}<br><b>Score:</b> %{y:.1f}<extra></extra>"
        )
        fig3.update_layout(showlegend=False, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig3, use_container_width=True)
    
    with col2:
        st.markdown("#### 📊 Statistics by Motivation:")
        for level in ["High", "Medium", "Low"]:
            if level in filtered["Motivation_Level"].values:
                subset = filtered[filtered["Motivation_Level"] == level]
                st.markdown(f"**{level} Motivation:**")
                st.write(f"• Avg: {subset['Exam_Score'].mean():.1f}")
                st.write(f"• Students: {len(subset)}")
                st.markdown("---")
    
    # Additional Comparative Analysis
    st.divider()
    st.markdown("### 🏫 School Type Comparison")
    
    school_comparison = filtered.groupby("School_Type").agg({
        "Exam_Score": "mean",
        "Hours_Studied": "mean",
        "Attendance": "mean"
    }).reset_index()
    
    fig4 = go.Figure()
    
    fig4.add_trace(go.Bar(
        name='Avg Exam Score',
        x=school_comparison['School_Type'],
        y=school_comparison['Exam_Score'],
        marker_color='#8b5cf6',
        hovertemplate='<b>%{x}</b><br>Avg Score: %{y:.1f}<extra></extra>'
    ))
    
    fig4.update_layout(
        title="Average Performance by School Type",
        xaxis_title="School Type",
        yaxis_title="Average Exam Score",
        showlegend=False,
        hovermode='x',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig4, use_container_width=True)

with tab2:
    # Eye-catching header for AI section
    st.markdown("""
        <div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                    padding: 30px; border-radius: 12px; margin-bottom: 25px; text-align: center;
                    box-shadow: 0 8px 20px rgba(240, 147, 251, 0.3);'>
            <h2 style='color: white; margin: 0; font-size: 2rem;'>🤖 AI-Powered Exam Score Predictor</h2>
            <p style='color: white; opacity: 0.95; margin: 10px 0 0 0; font-size: 1.2rem;'>
                Predict future performance using Machine Learning
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🤖 AI-Powered Exam Score Predictor")
    
    st.markdown("""
        <div class='info-box'>
        🧠 <b>How it works:</b> Our AI model learned from thousands of student records to understand 
        what factors lead to better exam scores. Adjust the sliders below to see predictions!
        </div>
    """, unsafe_allow_html=True)
    
    # Train model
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
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    @st.cache_resource
    def train_model():
        gbr = GradientBoostingRegressor(random_state=42)
        param_grid = {
            "n_estimators": [200, 300],
            "learning_rate": [0.03, 0.05],
            "max_depth": [3, 4],
            "subsample": [0.8, 0.9]
        }
        grid_search = GridSearchCV(
            estimator=gbr,
            param_grid=param_grid,
            cv=5,
            scoring="r2",
            n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        return grid_search.best_estimator_
    
    best_model = train_model()
    
    # Model performance
    y_pred = best_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🎯 Model Accuracy (R²)", f"{r2:.2%}")
    with col2:
        st.metric("📊 Average Error", f"±{mae:.1f} points")
    with col3:
        accuracy_pct = r2 * 100
        st.metric("✅ Prediction Confidence", f"{accuracy_pct:.0f}%")
    
    st.divider()
    
    # User Input Section
    st.markdown("### 🎯 Predict Your Exam Score")
    st.markdown("*Adjust the factors below to see how they affect the predicted score*")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📚 Study Habits")
        hours = st.slider(
            "Daily Study Hours",
            0, 12, 6,
            help="How many hours do you study each day?"
        )
        
        sleep = st.slider(
            "Sleep Hours per Night",
            4, 10, 7,
            help="Getting enough sleep is crucial for performance!"
        )
        
        tutoring = st.slider(
            "Tutoring Sessions per Month",
            0, 10, 2,
            help="Extra help can make a big difference"
        )
    
    with col2:
        st.markdown("#### 🎯 Performance Factors")
        attendance = st.slider(
            "Attendance Percentage",
            50, 100, 85,
            help="Being present matters!"
        )
        
        previous = st.slider(
            "Previous Exam Score",
            0, 100, 70,
            help="Your most recent exam result"
        )
        
        activity = st.slider(
            "Physical Activity (hours/week)",
            0, 10, 3,
            help="Exercise helps brain function!"
        )
    
    # Make prediction
    input_df = pd.DataFrame([[
        hours, attendance, sleep, previous, tutoring, activity
    ]], columns=features)
    
    prediction = best_model.predict(input_df)[0]
    
    # Display prediction with context
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        # Determine performance level
        if prediction >= 80:
            emoji = "🌟"
            level = "Excellent"
            color = "#10b981"
        elif prediction >= 70:
            emoji = "👍"
            level = "Good"
            color = "#3b82f6"
        elif prediction >= 60:
            emoji = "📈"
            level = "Average"
            color = "#f59e0b"
        else:
            emoji = "💪"
            level = "Needs Improvement"
            color = "#ef4444"
        
        st.markdown(f"""
            <div style='background: linear-gradient(135deg, {color}22 0%, {color}44 100%); 
                        padding: 30px; border-radius: 15px; text-align: center; 
                        border: 2px solid {color};'>
                <h1 style='color: {color}; margin: 0;'>{emoji}</h1>
                <h2 style='color: {color}; margin: 10px 0;'>Predicted Score: {prediction:.1f}</h2>
                <p style='color: {color}; font-size: 1.2rem; margin: 0;'>{level} Performance</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Recommendations
    st.markdown("### 💡 Personalized Recommendations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### ✅ Your Strengths:")
        strengths = []
        if hours >= 6:
            strengths.append("📚 Great study habits!")
        if attendance >= 90:
            strengths.append("🗓️ Excellent attendance!")
        if sleep >= 7:
            strengths.append("😴 Good sleep routine!")
        if activity >= 3:
            strengths.append("🏃 Active lifestyle!")
        
        if strengths:
            for s in strengths:
                st.success(s)
        else:
            st.info("Keep working on building good habits!")
    
    with col2:
        st.markdown("#### 🎯 Areas to Improve:")
        improvements = []
        if hours < 4:
            improvements.append("📚 Try studying 1-2 more hours daily")
        if attendance < 80:
            improvements.append("🗓️ Aim for better attendance")
        if sleep < 6:
            improvements.append("😴 Get more sleep for better focus")
        if previous < 60:
            improvements.append("📖 Review fundamentals from previous topics")
        
        if improvements:
            for imp in improvements:
                st.warning(imp)
        else:
            st.success("🌟 You're doing great! Keep it up!")

with tab3:
    # Striking header for insights section
    st.markdown("""
        <div style='background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 100%); 
                    padding: 30px; border-radius: 12px; margin-bottom: 25px; text-align: center;
                    box-shadow: 0 8px 20px rgba(6, 182, 212, 0.3);'>
            <h2 style='color: white; margin: 0; font-size: 2rem;'>🔍 Deep Insights & Analytics</h2>
            <p style='color: white; opacity: 0.95; margin: 10px 0 0 0; font-size: 1.2rem;'>
                Uncover what truly drives academic success
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🔍 What Really Matters? Feature Importance Analysis")
    
    st.markdown("""
        <div class='info-box'>
        🎓 <b>Understanding Impact:</b> This chart shows which factors have the biggest effect on exam scores.
        Longer bars mean bigger impact!
        </div>
    """, unsafe_allow_html=True)
    
    importance_df = pd.DataFrame({
        "Factor": features,
        "Importance": best_model.feature_importances_
    }).sort_values(by="Importance", ascending=False)
    
    # Create friendly names
    friendly_names = {
        "Hours_Studied": "📚 Study Hours",
        "Attendance": "🗓️ Attendance",
        "Sleep_Hours": "😴 Sleep Quality",
        "Previous_Scores": "📝 Past Performance",
        "Tutoring_Sessions": "👨‍🏫 Tutoring",
        "Physical_Activity": "🏃 Exercise"
    }
    
    importance_df["Factor_Display"] = importance_df["Factor"].map(friendly_names)
    importance_df["Importance_Pct"] = (importance_df["Importance"] * 100).round(1)
    
    fig5 = px.bar(
        importance_df,
        x="Importance_Pct",
        y="Factor_Display",
        orientation="h",
        title="Impact of Different Factors on Exam Performance",
        labels={"Importance_Pct": "Impact (%)", "Factor_Display": "Factor"},
        color="Importance_Pct",
        color_continuous_scale="Viridis",
        text="Importance_Pct"
    )
    
    fig5.update_traces(
        texttemplate='%{text:.1f}%',
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>Impact: %{x:.1f}%<extra></extra>'
    )
    
    fig5.update_layout(
        showlegend=False,
        height=400,
        xaxis_title="Percentage Impact on Exam Score",
        yaxis_title="",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig5, use_container_width=True)
    
    # Insights
    st.markdown("### 📊 Key Insights from the Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        top_factor = importance_df.iloc[0]
        st.markdown("#### 🏆 #1 Most Important Factor")
        st.markdown(f"### {top_factor['Factor_Display']}")
        st.success(f"This accounts for **{top_factor['Importance_Pct']:.1f}%** of the impact on exam scores!")
    
    with col2:
        # Calculate correlation
        corr_with_score = filtered[["Hours_Studied", "Attendance", "Sleep_Hours", "Exam_Score"]].corr()["Exam_Score"].drop("Exam_Score").sort_values(ascending=False)
        
        st.markdown("#### 📈 Correlation Insights")
        
        for factor, corr_val in corr_with_score.items():
            if factor == "Hours_Studied":
                display = "Study Hours"
            elif factor == "Attendance":
                display = "Attendance"
            else:
                display = "Sleep Hours"
            st.write(f"• **{display}**: {corr_val:.2f} correlation")
    
    # Performance distribution
    st.divider()
    st.markdown("### 🎯 Performance Categories")
    
    filtered_copy = filtered.copy()
    filtered_copy['Performance_Category'] = pd.cut(
        filtered_copy['Exam_Score'],
        bins=[0, 60, 70, 80, 100],
        labels=['Needs Improvement', 'Average', 'Good', 'Excellent']
    )
    
    category_counts = filtered_copy['Performance_Category'].value_counts()
    
    fig6 = px.pie(
        values=category_counts.values,
        names=category_counts.index,
        title="Distribution of Student Performance Levels",
        color_discrete_sequence=px.colors.sequential.RdBu,
        hole=0.4
    )
    
    fig6.update_traces(
        textposition='inside',
        textinfo='percent+label',
        hovertemplate='<b>%{label}</b><br>Students: %{value}<br>Percentage: %{percent}<extra></extra>'
    )
    
    fig6.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig6, use_container_width=True)

# Footer
st.divider()
st.markdown("""
    <div style='text-align: center; opacity: 0.7; padding: 20px;'>
    <p>📊 Dashboard powered by Machine Learning • Built with Streamlit & Plotly</p>
    <p>💡 Tip: Use the sidebar filters to explore different student segments!</p>
    </div>
""", unsafe_allow_html=True)
