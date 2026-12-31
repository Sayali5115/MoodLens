
import streamlit as st
import joblib
import pandas as pd

from preprocess import preprocess_text


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MoodLens | Understand Your Emotions",
    page_icon="💜",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. LOAD ORIGINAL COLAB MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load("models/emotion_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    mapping = joblib.load("models/emotion_mapping.pkl")

    reverse_mapping = {
        number: emotion
        for emotion, number in mapping.items()
    }

    return model, vectorizer, reverse_mapping


model, tfidf, reverse_mapping = load_model()


# ==========================================
# 3. EMOTION DETAILS
# ==========================================

emotion_icons = {
    "anger": "😠",
    "fear": "😨",
    "joy": "😊",
    "love": "❤️",
    "sadness": "😢",
    "surprise": "😲"
}


# ==========================================
# 4. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #F8F6FF;
    color: #29243A;
}

/* Main content width */
.block-container {
    max-width: 850px;
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

/* All normal text */
.stApp, .stApp p, .stApp label,
.stApp h1, .stApp h2, .stApp h3,
.stApp span {
    color: #29243A;
}

/* Header */
.hero {
    text-align: center;
    padding: 25px 10px 30px;
}

.hero h1 {
    color: #7046C8 !important;
    font-size: 48px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #77718A !important;
    font-size: 17px;
}

/* Section heading */
.section-title {
    color: #49347B;
    font-size: 23px;
    font-weight: 700;
    margin-bottom: 8px;
}

/* Input box */
.stTextArea textarea {
    background: #FFFFFF !important;
    color: #29243A !important;
    border: 1px solid #DDD4F0 !important;
    border-radius: 14px !important;
    font-size: 16px;
}

.stTextArea textarea::placeholder {
    color: #9992A8 !important;
}

/* Select box */
.stSelectbox div[data-baseweb="select"] > div {
    background: white !important;
    color: #29243A !important;
    border-radius: 10px;
    border-color: #DDD4F0 !important;
}

/* Button */
.stButton > button {
    background: #7652CE !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 13px !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #5D3EAC !important;
    color: white !important;
    border: none !important;
}

/* Result card */
.result-card {
    background: white;
    border: 1px solid #E6DDF7;
    border-radius: 20px;
    padding: 30px 20px;
    text-align: center;
    margin: 15px 0;
    box-shadow: 0 5px 20px rgba(80, 55, 130, 0.06);
}

.result-card .emoji {
    font-size: 55px;
}

.result-card .emotion {
    color: #7046C8;
    font-size: 34px;
    font-weight: 800;
    margin-top: 8px;
}

.result-card .description {
    color: #858093;
    font-size: 14px;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E6DDF7;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetric"] label {
    color: #77718A !important;
}

div[data-testid="stMetricValue"] {
    color: #7046C8 !important;
}

/* Divider */
hr {
    border-color: #E5DDF3 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #9992A8 !important;
    font-size: 13px;
    padding: 25px 0 5px;
}

/* Hide Streamlit branding */
#MainMenu {
    visibility: hidden;
}


/* ===== FINAL UI FIXES ===== */

/* Streamlit top header */
header[data-testid="stHeader"] {
    background: transparent !important;
}

/* Dropdown background */
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #DDD4F0 !important;
    border-radius: 12px !important;
    color: #29243A !important;
}

/* Dropdown text */
div[data-testid="stSelectbox"] div[data-baseweb="select"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
div[data-testid="stSelectbox"] div[data-baseweb="select"] div {
    color: #29243A !important;
}

/* Text area */
div[data-testid="stTextArea"] textarea {
    background-color: #FFFFFF !important;
    color: #29243A !important;
    border: 1px solid #DDD4F0 !important;
    border-radius: 14px !important;
    box-shadow: none !important;
}

/* Text area focus */
div[data-testid="stTextArea"] textarea:focus {
    border: 2px solid #9271DA !important;
    box-shadow: 0 0 0 2px rgba(146,113,218,0.12) !important;
}

/* Analyze button */
div.stButton > button {
    background: linear-gradient(90deg, #7652CE, #9673E5) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
}

/* Force button text to white */
div.stButton > button p,
div.stButton > button span {
    color: #FFFFFF !important;
}

/* Button hover */
div.stButton > button:hover {
    background: #6040B2 !important;
    color: #FFFFFF !important;
    transform: translateY(-2px);
}


</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>💜 MoodLens</h1>
    <p>
        Understand the emotions behind your words.
        <br>
        Powered by Natural Language Processing and Machine Learning.
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()


# ==========================================
# 6. INPUT SECTION
# ==========================================

st.markdown(
    '<div class="section-title">✍️ Explore your emotions</div>',
    unsafe_allow_html=True
)

st.write(
    "Write something about how you feel, "
    "and MoodLens will identify the emotion."
)

examples = {
    "Choose an example": "",
    "😊 Joy": "I am so happy today because I achieved something special!",
    "😢 Sadness": "I feel lonely and I miss my old friends.",
    "😠 Anger": "I am extremely frustrated with what happened today.",
    "😨 Fear": "I am worried and scared about my future.",
    "❤️ Love": "I feel lucky to have people who truly care about me.",
    "😲 Surprise": "I cannot believe I received such amazing news!"
}


if "user_text" not in st.session_state:
    st.session_state.user_text = ""


def select_example():
    selected = st.session_state.example
    st.session_state.user_text = examples[selected]


st.selectbox(
    "Try an example",
    options=list(examples.keys()),
    key="example",
    on_change=select_example
)


user_text = st.text_area(
    "Your text",
    key="user_text",
    height=140,
    placeholder="Start typing your thoughts here..."
)


st.write("")


# ==========================================
# 7. PREDICTION
# ==========================================

if st.button("✨  Analyze My Emotion", use_container_width=True):

    if not user_text.strip():

        st.warning("Please enter some text first.")

    else:

        cleaned_text = preprocess_text(user_text)

        if not cleaned_text.strip():

            st.warning("Please enter meaningful text.")

        else:

            try:

                text_vector = tfidf.transform([cleaned_text])

                prediction = model.predict(text_vector)[0]

                predicted_emotion = reverse_mapping[int(prediction)]

                probabilities = model.predict_proba(text_vector)[0]

                confidence = max(probabilities) * 100

                icon = emotion_icons.get(
                    predicted_emotion, "💭"
                )

                # Result heading
                st.divider()

                st.markdown(
                    '<div class="section-title">✨ Your Emotion Analysis</div>',
                    unsafe_allow_html=True
                )

                # Emotion result
                st.markdown(f"""
                <div class="result-card">
                    <div class="emoji">{icon}</div>
                    <div class="description">Detected emotion</div>
                    <div class="emotion">
                        {predicted_emotion.title()}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Confidence
                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2f}%"
                    )

                with col2:
                    st.metric(
                        "Emotion Categories",
                        len(reverse_mapping)
                    )

                # Probability chart
                st.write("")

                st.markdown(
                    '<div class="section-title">📊 Emotion Distribution</div>',
                    unsafe_allow_html=True
                )

                emotion_scores = {
                    reverse_mapping[int(label)]: float(probability) * 100
                    for label, probability
                    in zip(model.classes_, probabilities)
                }

                emotion_df = pd.DataFrame(
                    list(emotion_scores.items()),
                    columns=["Emotion", "Probability"]
                ).sort_values(
                    "Probability",
                    ascending=False
                )

                st.bar_chart(
                    emotion_df,
                    x="Emotion",
                    y="Probability",
                    color="#9271DA"
                )

                st.caption(
                    "The chart displays the model's estimated probability "
                    "for each emotion. These are not guaranteed measures "
                    "of a person's actual feelings."
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">
    💜 MoodLens
    <br>
    Built with Python | NLP | Scikit-learn | Streamlit
    <br>
    Original ML experiments performed in Google Colab.
</div>
""", unsafe_allow_html=True)

