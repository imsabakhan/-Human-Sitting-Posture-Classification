
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Sitting Posture | ML Project",
    page_icon="",
    layout="wide"
)

@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent.parent / "models" / "posture_classifier.joblib"
    return joblib.load(model_path)

bundle = load_model()
model = bundle["model"]
feature_columns = bundle["feature_columns"]

posture_names = {
    "TUP": "Upright",
    "TLF": "Leaning Forward",
    "TLB": "Leaning Backward",
    "TLL": "Leaning Left",
    "TLR": "Leaning Right"
}

st.markdown("""
<style>
.stApp {
    background-color: #F5F4ED;
    color: #253B32;
}
.block-container {
    max-width: 1100px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}
h1, h2, h3 {
    color: #253B32 !important;
    font-family: sans-serif;
}
p, label {
    color: #53675A;
}
.hero {
    background: linear-gradient(120deg, #E4EDE1, #D5E3D4);
    padding: 34px;
    border-radius: 18px;
    border: 1px solid #D0DFCF;
    margin-bottom: 28px;
}
.eyebrow {
    color: #52745B;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: 12px;
    font-weight: 700;
}
.hero-title {
    font-size: 34px;
    font-weight: 750;
    color: #253B32;
    margin: 10px 0;
}
.hero-text {
    color: #526A59;
    font-size: 16px;
    line-height: 1.7;
    max-width: 700px;
}
.section-title {
    color: #365B4A;
    font-size: 19px;
    font-weight: 700;
    margin-top: 15px;
}
.result-card {
    background: #FFFFFF;
    border: 1px solid #DCE5D9;
    border-left: 5px solid #527D5B;
    padding: 24px;
    border-radius: 12px;
    margin: 15px 0;
}
.result-name {
    font-size: 27px;
    font-weight: 750;
    color: #365B4A;
}
div[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px solid #DCE5D9;
    padding: 16px;
    border-radius: 13px;
}
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCE5D9;
    padding: 18px;
    border-radius: 12px;
}
div[data-testid="stMetric"] label {
    color: #66806B;
}
.stButton button,
.stDownloadButton button {
    background-color: #365B4A !important;
    color: #FFFFFF !important;
    border: 1px solid #365B4A !important;
    border-radius: 9px;
    font-weight: 600;
}

.stButton button p,
.stDownloadButton button p,
.stButton button span,
.stDownloadButton button span {
    color: #FFFFFF !important;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background-color: #253B32 !important;
    border-color: #253B32 !important;
    color: #FFFFFF !important;
}
hr {
    border-color: #DCE5D9;
}
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="hero">
    <div class="eyebrow">MACHINE LEARNING PROJECT</div>
    <div class="hero-title">Sitting Posture Classification</div>
    <div class="hero-text">
        Exploring human sitting posture through machine learning.
        Upload 3D pose coordinates and let the model classify
        five different upper-body sitting postures.
    </div>
</div>
""", unsafe_allow_html=True)

# Upload
st.markdown('<div class="section-title">01 &nbsp; Upload your data</div>',
            unsafe_allow_html=True)

st.write("Choose a CSV file containing the 99 pose-coordinate features.")
# Sample CSV download
sample_data_path = (
    Path(__file__).resolve().parent.parent / "data.csv"
)

sample_data = pd.read_csv(sample_data_path)

sample_csv = sample_data[feature_columns].head(5).to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Sample CSV",
    data=sample_csv,
    file_name="sample_pose_coordinates.csv",
    mime="text/csv"
)

uploaded_file = st.file_uploader(
    "Select your CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        if data.empty:
            st.error("The uploaded file is empty.")

        else:
            missing = [
                col for col in feature_columns
                if col not in data.columns
            ]

            if missing:
                st.error(
                    f"Missing {len(missing)} required coordinate features."
                )

            else:
                X_new = data[feature_columns].apply(
                    pd.to_numeric, errors="coerce"
                )

                if X_new.isnull().values.any():
                    st.error(
                        "Please check your CSV. Some coordinate values "
                        "are missing or non-numeric."
                    )

                else:
                    predictions = model.predict(X_new)
                    probabilities = model.predict_proba(X_new)
                    confidence = probabilities.max(axis=1) * 100

                    results = pd.DataFrame({
                        "Posture": [
                            posture_names.get(p, p)
                            for p in predictions
                        ],
                        "Code": predictions,
                        "Confidence (%)": confidence.round(2)
                    })

                    st.divider()

                    st.markdown(
                        '<div class="section-title">02 &nbsp; '
                        'Classification results</div>',
                        unsafe_allow_html=True
                    )

                    st.write(
                        f"The model analysed **{len(results)} records**."
                    )

                    if len(results) == 1:
                        st.markdown(f"""
                        <div class="result-card">
                            <div class="eyebrow">PREDICTED POSTURE</div>
                            <div class="result-name">
                                {results.iloc[0]['Posture']}
                            </div>
                            <p>Posture code: <b>{results.iloc[0]['Code']}</b></p>
                            <p>Model confidence: 
                            <b>{results.iloc[0]['Confidence (%)']:.2f}%</b></p>
                        </div>
                        """, unsafe_allow_html=True)

                    else:
                        c1, c2 = st.columns(2)

                        c1.metric("Records analysed", len(results))
                        c2.metric(
                            "Average confidence",
                            f"{confidence.mean():.2f}%"
                        )

                    st.markdown("#### Individual predictions")
                    st.dataframe(
                        results,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.markdown("#### Posture distribution")
                    distribution = results["Posture"].value_counts()
                    st.bar_chart(distribution, color="#527D5B")

                    csv_output = results.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download prediction report",
                        data=csv_output,
                        file_name="posture_predictions.csv",
                        mime="text/csv"
                    )

    except Exception as error:
        st.error(f"Unable to process the file: {error}")

else:
    st.info("Your classification results will appear here after uploading a CSV.")

st.divider()

st.markdown("""
<p style="text-align:center; color:#7D8D7D; font-size:13px;">
    Built with Python · Pandas · Scikit-learn · Streamlit
    <br>Human Sitting Posture Classification
</p>
""", unsafe_allow_html=True)
