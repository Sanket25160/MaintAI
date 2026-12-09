
import streamlit as st
import tensorflow as tf
import joblib
import pandas as pd

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Industrial Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    .main-title {
        font-size: 34px;
        font-weight: 750;
        color: var(--text-color);
        margin-bottom: 5px;
    }

    .subtitle {
        color: #a6b0c0;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 21px;
        font-weight: 650;
        margin-bottom: 10px;
    }

    .metric-card {
        background: #192536;
        border: 1px solid #344258;
        border-radius: 14px;
        padding: 22px;
        text-align: center;
        min-height: 125px;
    }

    .metric-label {
        color: #a6b0c0;
        font-size: 14px;
    }

    .metric-value {
        color: #ffffff;
        font-size: 30px;
        font-weight: 700;
        margin-top: 8px;
    }

    div.stButton > button {
        width: 100%;
        height: 48px;
        border-radius: 9px;
        font-weight: 650;
        font-size: 16px;
    }

    [data-testid="stSidebar"] {
        background-color: #111b2a;
    }

    .footer {
        color: #8491a3;
        text-align: center;
        font-size: 13px;
        padding-top: 15px;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL AND PREPROCESSING FILES
# =====================================================

@st.cache_resource
def load_assets():

    scaler = joblib.load("scaler.pkl")
    feature_columns = joblib.load("feature_columns.pkl")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(len(feature_columns),)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.load_weights("ann_model.weights.h5")

    return model, scaler, feature_columns


try:
    model, scaler, feature_columns = load_assets()

except Exception as e:
    st.error("Unable to load the ANN model or preprocessing files.")
    st.exception(e)
    st.stop()


# Check the expected feature columns
expected_features = {
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type_L",
    "Type_M"
}

if set(feature_columns) != expected_features:
    st.error(
        "Feature mismatch! Your saved feature_columns.pkl "
        "does not match the corrected 7-feature ANN."
    )
    st.write("Loaded features:", feature_columns)
    st.stop()


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-title">⚙️ Industrial Maintenance AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predictive maintenance powered by an Artificial Neural Network'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("⚙️ System Overview")

    st.write("**Model Architecture**")
    st.write("Artificial Neural Network")

    st.write("**Dataset**")
    st.write("AI4I 2020 Predictive Maintenance")

    st.write("**Prediction Type**")
    st.write("Binary Classification")

    st.write("**Input Features**")
    st.write("7 machine parameters")

    st.divider()

    st.subheader("About the Project")

    st.write(
        "This application uses machine operating parameters "
        "to predict the likelihood of machine failure."
    )

    st.caption(
        "Developed using Python, TensorFlow, "
        "Scikit-learn and Streamlit."
    )


# =====================================================
# SENSOR INPUT SECTION
# =====================================================

st.markdown(
    '<div class="section-title">📊 Machine Sensor Parameters</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter the machine's current operating conditions below."
)

col1, col2 = st.columns(2)

with col1:

    st.subheader("Operating Temperature")

    air_temp = st.number_input(
        "Air Temperature (K)",
        min_value=250.0,
        max_value=350.0,
        value=300.0,
        step=0.1
    )

    process_temp = st.number_input(
        "Process Temperature (K)",
        min_value=250.0,
        max_value=400.0,
        value=310.0,
        step=0.1
    )

    st.subheader("Machine Type")

    machine_type = st.selectbox(
        "Select Machine Type",
        ["L", "M", "H"],
        help="L = Low, M = Medium, H = High quality variant"
    )


with col2:

    st.subheader("Mechanical Parameters")

    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=0,
        max_value=5000,
        value=1500
    )

    torque = st.number_input(
        "Torque (Nm)",
        min_value=0.0,
        max_value=100.0,
        value=40.0,
        step=0.1
    )

    tool_wear = st.number_input(
        "Tool Wear (minutes)",
        min_value=0,
        max_value=3000,
        value=100
    )


st.divider()


# =====================================================
# PREDICTION FUNCTION
# =====================================================

if st.button("🔍 Analyze Machine Condition"):

    # Validate temperature relationship
    if process_temp <= air_temp:

        st.error(
            "Process temperature should be higher than "
            "air temperature. Please check your inputs."
        )

    else:

        # Create input DataFrame
        input_data = pd.DataFrame([{
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
            "Type_L": int(machine_type == "L"),
            "Type_M": int(machine_type == "M")
        }])

        # Maintain training feature order
        input_data = input_data.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Apply fitted scaler
        input_scaled = scaler.transform(input_data)

        # ANN prediction
        prediction_probability = float(
            model.predict(input_scaled, verbose=0)[0][0]
        )

        # Classification threshold
        threshold = 0.5

        prediction = (
            1 if prediction_probability >= threshold else 0
        )

        # =============================================
        # RESULTS
        # =============================================

        st.divider()

        st.markdown(
            '<div class="section-title">📈 Analysis Results</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">
                        Predicted Failure Probability
                    </div>
                    <div class="metric-value">
                        {prediction_probability * 100:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with result_col2:

            if prediction == 1:

                st.markdown(
                    """
                    <div class="metric-card">
                        <div class="metric-label">
                            Machine Condition
                        </div>
                        <div class="metric-value" style="color:#ff6b6b;">
                            ⚠️ Failure Predicted
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    """
                    <div class="metric-card">
                        <div class="metric-label">
                            Machine Condition
                        </div>
                        <div class="metric-value" style="color:#4ade80;">
                            ✓ No Failure Predicted
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        # Probability visualization
        st.subheader("Failure Probability Indicator")

        st.progress(prediction_probability)

        st.caption(
            f"ANN output: {prediction_probability:.4f} | "
            f"Classification threshold: {threshold:.2f}"
        )

        # Recommendations
        st.subheader("System Recommendation")

        if prediction == 1:

            st.warning(
                "The ANN predicts a machine failure. "
                "Consider inspecting the machine and reviewing "
                "its operating conditions."
            )

        else:

            st.success(
                "The ANN does not predict a machine failure "
                "for the supplied operating conditions."
            )

        st.info(
            "This is a machine-learning prediction, not a "
            "guarantee of actual machine condition. The model "
            "output is not necessarily a calibrated real-world risk."
        )

        # Input summary
        with st.expander("View Submitted Sensor Parameters"):

            st.dataframe(
                input_data,
                use_container_width=True
            )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        Industrial Maintenance Prediction System |
        Artificial Neural Network
        <br>
        Built with Python, TensorFlow and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
