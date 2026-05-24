import cv2
import os
import pandas as pd

data = []

# Function to extract features
def extract_features(image_path):

    img = cv2.imread(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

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

    total_area = 0
    total_perimeter = 0

    x_min = 99999
    y_min = 99999

    x_max = 0
    y_max = 0

    contour_count = len(contours)

    for contour in contours:

        area = cv2.contourArea(contour)
        total_area += area

        perimeter = cv2.arcLength(contour, True)
        total_perimeter += perimeter

        x, y, w, h = cv2.boundingRect(contour)

        x_min = min(x_min, x)
        y_min = min(y_min, y)

        x_max = max(x_max, x + w)
        y_max = max(y_max, y + h)

    width = x_max - x_min
    height = y_max - y_min

    aspect_ratio = width / height

    return [
        contour_count,
        total_area,
        total_perimeter,
        width,
        height,
        aspect_ratio
    ]


# GENUINE SIGNATURES
genuine_folder = "dataset/genuine"

for file in os.listdir(genuine_folder):

    path = os.path.join(genuine_folder, file)

    features = extract_features(path)

    features.append("Genuine")

    data.append(features)


# FORGED SIGNATURES
forged_folder = "dataset/forged"

for file in os.listdir(forged_folder):

    path = os.path.join(forged_folder, file)

    features = extract_features(path)

    features.append("Forged")

    data.append(features)


# Create DataFrame
columns = [
    "Contour_Count",
    "Area",
    "Perimeter",
    "Width",
    "Height",
    "Aspect_Ratio",
    "Label"
]

df = pd.DataFrame(data, columns=columns)

# Save CSV
df.to_csv("signature_dataset.csv", index=False)

print(df)

print("\nDataset saved as signature_dataset.csv")