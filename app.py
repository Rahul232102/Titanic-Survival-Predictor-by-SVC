import streamlit as st
import pandas as pd
import joblib

# ==========================
# PAGE CONFIG
# ==========================
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# ==========================
# LOAD MODEL
# ==========================
model = joblib.load("titanic_model.pkl")
scaler = joblib.load("scaler.pkl")

# ==========================
# CUSTOM CSS
# ==========================
st.markdown("""
<style>

/* Animated Background */
.stApp {
    background: linear-gradient(-45deg, #0f2027, #203a43, #2c5364, #1c92d2);
    background-size: 400% 400%;
    animation: gradientBG 12s ease infinite;
    color: white;
}

@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

/* Title */
.title{
    text-align:center;
    color:#00FFD1;
    font-size:42px;
    font-weight:bold;
    text-shadow: 2px 2px 10px rgba(0,0,0,0.5);
}

/* Subtitle */
.subtitle{
    text-align:center;
    font-size:18px;
    color:white;
}

/* Developer Name */
.creator{
    text-align:center;
    font-size:24px;
    font-weight:bold;
    color:#FFD700;
    margin-top:10px;
    margin-bottom:20px;
}

/* Labels */
label {
    color:white !important;
    font-weight:bold !important;
}

/* Input Fields */
.stSelectbox div[data-baseweb="select"] > div {
    background-color:white;
    color:black;
    border-radius:10px;
}

.stNumberInput input {
    background-color:white !important;
    color:black !important;
}

/* Button */
.stButton > button{
    width:100%;
    height:55px;
    font-size:20px;
    font-weight:bold;
    border-radius:12px;
    background:linear-gradient(90deg,#00C9A7,#00E4FF);
    color:black;
    border:none;
}

/* Slider */
.stSlider {
    padding-top:10px;
}

/* Prediction Heading */
.prediction-title{
    text-align:center;
    font-size:32px;
    font-weight:bold;
    margin-top:15px;
}

</style>
""", unsafe_allow_html=True)

# ==========================
# HEADER
# ==========================
st.markdown(
    "<div class='title'>🚢 Titanic Survival Predictor</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Predict whether a passenger survived the Titanic disaster</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='creator'>Built by Rahul Maurya</div>",
    unsafe_allow_html=True
)

st.write("")

# ==========================
# INPUT SECTION
# ==========================
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Passenger Class",
        [1, 2, 3]
    )

    sex = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    age = st.slider(
        "Age",
        min_value=0,
        max_value=100,
        value=25
    )

    sibsp = st.slider(
        "Siblings / Spouses Aboard",
        min_value=0,
        max_value=10,
        value=0
    )

with col2:
    parch = st.slider(
        "Parents / Children Aboard",
        min_value=0,
        max_value=10,
        value=0
    )

    fare = st.slider(
        "Ticket Fare",
        min_value=0.0,
        max_value=512.33,
        value=32.0,
        step=1.0
    )

    embarked = st.selectbox(
        "Port of Embarkation",
        ["S", "C", "Q"]
    )

# ==========================
# ENCODING
# ==========================

# Gender Encoding
sex_encoded = 1 if sex == "Male" else 0

# Alone Feature
alone = 1 if (sibsp + parch) == 0 else 0

# Embarked Encoding
embarked_mapping = {
    "S": 0,
    "C": 1,
    "Q": 2
}

embarked_encoded = embarked_mapping[embarked]

# ==========================
# PREDICTION
# ==========================
if st.button("Predict Survival"):

    data = pd.DataFrame({
        "pclass": [pclass],
        "sex": [sex_encoded],
        "age": [age],
        "sibsp": [sibsp],
        "parch": [parch],
        "fare": [fare],
        "embarked": [embarked_encoded],
        "alone": [alone]
    })

    try:
        data_scaled = scaler.transform(data)

        prediction = model.predict(data_scaled)[0]

        st.write("")
        st.subheader("Prediction Result")

        if prediction == 1:

            st.markdown(
                """
                <div style="
                    background-color:#00C853;
                    color:white;
                    padding:15px;
                    border-radius:12px;
                    text-align:center;
                    font-size:24px;
                    font-weight:bold;">
                    🎉 Passenger would have SURVIVED
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <h1 style='text-align:center;
                           color:#00FF7F;
                           font-weight:bold;'>
                    SURVIVED
                </h1>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div style="
                    background-color:#FF4B4B;
                    color:white;
                    padding:15px;
                    border-radius:12px;
                    text-align:center;
                    font-size:24px;
                    font-weight:bold;">
                    ❌ Passenger would NOT have survived
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <h1 style='text-align:center;
                           color:#FF4B4B;
                           font-weight:bold;'>
                    NOT SURVIVED
                </h1>
                """,
                unsafe_allow_html=True
            )

        try:
            probability = model.predict_proba(data_scaled)[0][1]

            st.markdown(
                f"""
                <h3 style='text-align:center;
                           color:white;
                           font-weight:bold;'>
                    Survival Probability: {probability:.2%}
                </h3>
                """,
                unsafe_allow_html=True
            )

            st.progress(float(probability))

        except:
            pass

    except Exception as e:
        st.error(f"Error: {e}")