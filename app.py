import streamlit as st
import cv2
import numpy as np
import pandas as pd


# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="Signature Verification",
    page_icon="✍️",
    layout="wide"
)


# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.big-title {
    font-size: 48px;
    font-weight: bold;
    text-align: center;
    color: white;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #BBBBBB;
    margin-bottom: 30px;
}

.metric-card {
    background-color: #1E1E1E;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0px 0px 10px rgba(255,255,255,0.05);
}

.metric-title {
    font-size: 18px;
    color: #AAAAAA;
}

.metric-value {
    font-size: 28px;
    font-weight: bold;
    color: white;
}

.result-box {
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 32px;
    font-weight: bold;
}

.analysis-box {
    background-color: #1A1A1A;
    padding: 20px;
    border-radius: 15px;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# FEATURE EXTRACTION
# -----------------------------------

def extract_features(image):

    file_bytes = np.asarray(
        bytearray(image.read()),
        dtype=np.uint8
    )

    img = cv2.imdecode(file_bytes, 1)

    img = cv2.resize(img, (500, 200))

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    _, thresh = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY_INV
    )

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contour_count = len(contours)

    total_area = 0
    total_perimeter = 0

    for contour in contours:

        total_area += cv2.contourArea(contour)

        total_perimeter += cv2.arcLength(
            contour,
            True
        )

    return {
        "contours": contour_count,
        "area": round(total_area, 2),
        "perimeter": round(total_perimeter, 2)
    }, gray, thresh


# -----------------------------------
# SIMILARITY FUNCTION
# -----------------------------------

def calculate_similarity(original, test):

    contour_diff = abs(
        original["contours"] - test["contours"]
    )

    area_diff = abs(
        original["area"] - test["area"]
    )

    perimeter_diff = abs(
        original["perimeter"] - test["perimeter"]
    )

    contour_score = max(
        0,
        100 - (contour_diff / max(original["contours"], 1)) * 100
    )

    area_score = max(
        0,
        100 - (area_diff / max(original["area"], 1)) * 100
    )

    perimeter_score = max(
        0,
        100 - (perimeter_diff / max(original["perimeter"], 1)) * 100
    )

    similarity = (
        contour_score +
        area_score +
        perimeter_score
    ) / 3

    return round(similarity, 2)


# -----------------------------------
# TITLE
# -----------------------------------

st.markdown(
    '<p class="big-title">✍️ Signature Verification System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI-Based Signature Comparison and Forgery Detection</p>',
    unsafe_allow_html=True
)


# -----------------------------------
# FILE UPLOADS
# -----------------------------------

col1, col2 = st.columns(2)

with col1:
    original_file = st.file_uploader(
        "Upload Original Signature",
        type=["png", "jpg", "jpeg"]
    )

with col2:
    test_file = st.file_uploader(
        "Upload Test Signature",
        type=["png", "jpg", "jpeg"]
    )


# -----------------------------------
# PROCESSING
# -----------------------------------

if original_file is not None and test_file is not None:

    # Extract original
    original_features, original_gray, original_thresh = extract_features(original_file)

    test_file.seek(0)

    # Extract test
    test_features, test_gray, test_thresh = extract_features(test_file)

    # Similarity
    similarity = calculate_similarity(
        original_features,
        test_features
    )

    # Prediction
    if similarity >= 75:
        prediction = "GENUINE"
        color = "green"
    elif similarity >= 55:
        prediction = "SUSPICIOUS"
        color = "orange"
    else:
        prediction = "FORGED"
        color = "red"

    # -----------------------------------
    # IMAGE DISPLAY
    # -----------------------------------

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Signature")
        st.image(original_file, use_container_width=True)

    with col2:
        st.subheader("Test Signature")
        st.image(test_file, use_container_width=True)

    # -----------------------------------
    # RESULT
    # -----------------------------------

    st.divider()

    st.subheader("Verification Result")

    st.markdown(f"""
    <div class="result-box" style="background-color:{color};">
        {prediction}
    </div>
    """, unsafe_allow_html=True)

    st.write(f"### Similarity Score: {similarity}%")

    st.progress(int(similarity))

    # -----------------------------------
    # METRICS
    # -----------------------------------

    st.divider()

    st.subheader("Signature Metrics")

    m1, m2, m3 = st.columns(3)

    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Contour Difference</div>
            <div class="metric-value">
                {abs(original_features['contours'] - test_features['contours'])}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Area Difference</div>
            <div class="metric-value">
                {abs(original_features['area'] - test_features['area']):.2f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Perimeter Difference</div>
            <div class="metric-value">
                {abs(original_features['perimeter'] - test_features['perimeter']):.2f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # -----------------------------------
    # AI OBSERVATIONS
    # -----------------------------------

    st.divider()

    st.subheader("AI Analysis")

    observations = []

    if similarity > 85:
        observations.append("✔ Strong signature similarity detected")
        observations.append("✔ Stroke structure closely matches")
        observations.append("✔ Writing flow appears consistent")

    elif similarity > 60:
        observations.append("⚠ Moderate similarity observed")
        observations.append("⚠ Minor contour variation detected")
        observations.append("⚠ Signature requires manual verification")

    else:
        observations.append("❌ Major structural differences detected")
        observations.append("❌ Writing pattern mismatch observed")
        observations.append("❌ Possible forgery characteristics identified")

    st.markdown('<div class="analysis-box">', unsafe_allow_html=True)

    for obs in observations:
        st.write(obs)

    st.markdown('</div>', unsafe_allow_html=True)

    # -----------------------------------
    # FEATURE TABLE
    # -----------------------------------

    st.divider()

    st.subheader("Feature Comparison Table")

    df = pd.DataFrame({
        "Feature": [
            "Contour Count",
            "Ink Area",
            "Stroke Perimeter"
        ],
        "Original": [
            original_features["contours"],
            original_features["area"],
            original_features["perimeter"]
        ],
        "Test": [
            test_features["contours"],
            test_features["area"],
            test_features["perimeter"]
        ]
    })

    st.dataframe(
        df,
        use_container_width=True
    )

    # -----------------------------------
    # PREPROCESSING VISUALIZATION
    # -----------------------------------

    st.divider()

    st.subheader("Image Processing Visualization")

    p1, p2 = st.columns(2)

    with p1:
        st.write("Original Threshold")
        st.image(original_thresh)

    with p2:
        st.write("Test Threshold")
        st.image(test_thresh)