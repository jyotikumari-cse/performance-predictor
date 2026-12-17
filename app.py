import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# MIDNIGHT VIOLET THEME
# ==========================================

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #211344 0%, transparent 35%),
        radial-gradient(circle at 90% 80%, #102c43 0%, transparent 35%),
        #090817;

    color: #F3F0FF;
}

/* REMOVE DEFAULT HEADER */

header[data-testid="stHeader"] {
    background: transparent;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: #100D22;
    border-right: 1px solid #302451;
}

section[data-testid="stSidebar"] * {
    color: #EAE5FF;
}

/* MAIN CONTENT */

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* ANIMATIONS */

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(18px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes glow {
    0% {
        box-shadow: 0 0 8px rgba(139,92,246,0.15);
    }
    50% {
        box-shadow: 0 0 22px rgba(77,235,255,0.20);
    }
    100% {
        box-shadow: 0 0 8px rgba(139,92,246,0.15);
    }
}

/* MAIN TITLE */

.main-title {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1px;
    background: linear-gradient(
        90deg,
        #B99AFF,
        #4DEBFF
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: fadeUp 0.8s ease;
    margin-bottom: 8px;
}

/* SUBTITLE */

.sub-title {
    color: #A9A1C7;
    font-size: 15px;
    margin-bottom: 28px;
}

/* CARDS */

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #19142F,
        #111B30
    );

    border: 1px solid #35285B;
    border-radius: 16px;
    padding: 20px;
    animation: fadeUp 0.7s ease;
    transition: 0.3s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-5px);
    border-color: #4DEBFF;
    animation: glow 2s infinite;
}

div[data-testid="stMetricLabel"] {
    color: #AFA6D1 !important;
}

div[data-testid="stMetricValue"] {
    color: #4DEBFF !important;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(
        100deg,
        #7951DB,
        #4A9BEA
    );

    color: white;
    border: none;
    border-radius: 11px;
    padding: 10px 25px;
    font-weight: 700;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 0 20px rgba(77,235,255,0.35);
    border: none;
}

/* INPUT FIELDS */

.stNumberInput input,
.stSlider,
.stSelectbox div[data-baseweb="select"] {
    background-color: #17132B !important;
    color: white !important;
    border-radius: 10px;
}

/* TABS */

.stTabs [data-baseweb="tab"] {
    color: #BDB3DE;
}

.stTabs [aria-selected="true"] {
    color: #4DEBFF !important;
}

/* DATAFRAME */

.stDataFrame {
    border: 1px solid #35285B;
    border-radius: 12px;
}

/* DIVIDER */

hr {
    border-color: #30264C;
}

/* INFO BOX */

div[data-testid="stAlert"] {
    background: #17132B;
    border: 1px solid #493477;
    border-radius: 12px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #77718F;
    font-size: 12px;
    padding: 30px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# DATA GENERATION
# ==========================================

@st.cache_data
def generate_dataset():

    np.random.seed(42)

    total = 700

    attendance = np.random.randint(40, 101, total)
    internal = np.random.randint(20, 101, total)
    previous = np.random.randint(20, 101, total)

    noise = np.random.normal(0, 5, total)

    final_marks = (
        0.30 * attendance
        + 0.35 * internal
        + 0.35 * previous
        + noise
    )

    final_marks = np.clip(final_marks, 0, 100)

    df = pd.DataFrame({
        "Attendance": attendance,
        "Internal Marks": internal,
        "Previous Marks": previous,
        "Final Marks": final_marks.round(2)
    })

    df["Performance"] = pd.cut(
        df["Final Marks"],
        bins=[0, 40, 60, 75, 100],
        labels=[
            "Needs Improvement",
            "Average",
            "Good",
            "Excellent"
        ],
        include_lowest=True
    )

    return df


# ==========================================
# MODEL TRAINING
# ==========================================

@st.cache_resource
def train_models():

    df = generate_dataset()

    X = df[
        ["Attendance", "Internal Marks", "Previous Marks"]
    ]

    y = df["Final Marks"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    models = {

        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42
        )

    }

    results = []
    trained_models = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        results.append({
            "Model": name,
            "MAE": round(
                mean_absolute_error(y_test, predictions), 2
            ),
            "RMSE": round(
                np.sqrt(mean_squared_error(y_test, predictions)), 2
            ),
            "R2 Score": round(
                r2_score(y_test, predictions), 4
            )
        })

        trained_models[name] = model

    results_df = pd.DataFrame(results)

    best_name = results_df.sort_values(
        "R2 Score",
        ascending=False
    ).iloc[0]["Model"]

    return trained_models, results_df, best_name


# ==========================================
# LOAD DATA AND MODEL
# ==========================================

df = generate_dataset()

models, model_results, best_model_name = train_models()

best_model = models[best_model_name]


# ==========================================
# SESSION HISTORY
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:#B99AFF;'>📑 PERFORMANCE PREDICTOR</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='color:#8F87AC;'>ACADEMIC INTELLIGENCE</p>",
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Prediction",
            "Analytics",
            "Insights",
            "History"
        ]
    )

    st.divider()

    st.markdown("### ⚡ Model Status")

    st.success("Model Ready")

    st.caption("Demo dataset: 700 records")


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Welcome to Performance Predictor</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Your academic performance at a glance.</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", len(df))

    col2.metric(
        "Average Marks",
        f"{df['Final Marks'].mean():.1f}"
    )

    col3.metric(
        "Average Attendance",
        f"{df['Attendance'].mean():.1f}%"
    )

    col4.metric(
        "Best Model R²",
        f"{model_results['R2 Score'].max():.3f}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("📊 Performance Distribution")

        fig = px.histogram(
            df,
            x="Final Marks",
            nbins=20,
            template="plotly_dark",
            color_discrete_sequence=["#9B7BFF"]
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("📈 Academic Performance")

        category_counts = (
            df["Performance"].value_counts().reset_index()
        )

        category_counts.columns = [
            "Performance",
            "Students"
        ]

        fig = px.pie(
            category_counts,
            names="Performance",
            values="Students",
            hole=0.55,
            template="plotly_dark",
            color_discrete_sequence=[
                "#9B7BFF",
                "#4DEBFF",
                "#7B61FF",
                "#FF8BD1"
            ]
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ==========================================
# PREDICTION
# ==========================================

elif page == "Prediction":

    st.markdown(
        '<div class="main-title">Student Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Enter academic details to estimate final marks.</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1, 1])

    with left:

        st.subheader("Student Details")

        attendance = st.slider(
            "Attendance Percentage",
            0, 100, 80
        )

        internal = st.slider(
            "Internal Marks",
            0, 100, 75
        )

        previous = st.slider(
            "Previous Exam Marks",
            0, 100, 70
        )

        predict_button = st.button(
            "✨ Generate Prediction",
            use_container_width=True
        )

    with right:

        st.subheader("Prediction Result")

        if predict_button:

            input_data = pd.DataFrame([{
                "Attendance": attendance,
                "Internal Marks": internal,
                "Previous Marks": previous
            }])

            # Generate prediction

            prediction = float(
                best_model.predict(input_data)[0]
            )

            prediction = float(
                np.clip(prediction, 0, 100)
            )

            # Performance category

            if prediction >= 75:

                category = "Excellent"

            elif prediction >= 60:

                category = "Good"

            elif prediction >= 40:

                category = "Average"

            else:

                category = "Needs Improvement"

            # Display prediction

            st.success(
                "Prediction Generated Successfully!"
            )

            st.metric(
                label="Estimated Final Marks",
                value=f"{prediction:.1f}/100"
            )

            st.caption(
                f"Performance Category: {category}"
            )

            # Save prediction history

            st.session_state.history.append({
                "Attendance": attendance,
                "Internal Marks": internal,
                "Previous Marks": previous,
                "Predicted Marks": round(prediction, 2),
                "Performance": category
            })

            st.info(
                "This is an estimate based on a synthetic demonstration dataset, not a guaranteed exam result."
            )

        else:

            st.info(
                "Enter the student details and generate a prediction."
            )


# ==========================================
# ANALYTICS
# ==========================================

elif page == "Analytics":

    st.markdown(
        '<div class="main-title">Performance Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Explore academic patterns and trends.</div>',
        unsafe_allow_html=True
    )

    st.subheader("Attendance vs Final Marks")

    fig = px.scatter(
        df,
        x="Attendance",
        y="Final Marks",
        color="Performance",
        template="plotly_dark",
        color_discrete_sequence=[
            "#9B7BFF",
            "#4DEBFF",
            "#FF8BD1",
            "#7B61FF"
        ]
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Marks Comparison")

    fig = px.box(
        df,
        y=[
            "Internal Marks",
            "Previous Marks",
            "Final Marks"
        ],
        template="plotly_dark",
        color_discrete_sequence=["#9B7BFF"]
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================
# INSIGHTS
# ==========================================

elif page == "Insights":

    st.markdown(
        '<div class="main-title">Academic Insights</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Key observations from the student dataset.</div>',
        unsafe_allow_html=True
    )

    average_attendance = df["Attendance"].mean()

    average_internal = df["Internal Marks"].mean()

    average_previous = df["Previous Marks"].mean()

    average_final = df["Final Marks"].mean()

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Average Internal Marks",
            f"{average_internal:.1f}"
        )

        st.metric(
            "Average Previous Marks",
            f"{average_previous:.1f}"
        )

    with col2:

        st.metric(
            "Average Final Marks",
            f"{average_final:.1f}"
        )

        st.metric(
            "Average Attendance",
            f"{average_attendance:.1f}%"
        )

    st.divider()

    st.subheader("Model Evaluation")

    st.dataframe(
        model_results,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "R², MAE and RMSE are evaluation measures calculated on a held-out test split."
    )


# ==========================================
# HISTORY
# ==========================================

elif page == "History":

    st.markdown(
        '<div class="main-title">Prediction History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Review your current session predictions.</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download History",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No predictions have been generated in this session yet."
        )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    VIOLET • STUDENT PERFORMANCE SYSTEM
    <br><br>
    Built with Python and Streamlit
</div>
""", unsafe_allow_html=True)