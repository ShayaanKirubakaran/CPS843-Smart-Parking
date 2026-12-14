
import cv2
import joblib
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path
from skimage.feature import hog

from extract_spaces import extract_parking_space

# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = BASE_DIR / "data" / "raw" / "parking_lot.jpg"
XML_PATH = BASE_DIR / "data" / "raw" / "parking_lot.xml"

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

OUTPUT_PATH = (
    BASE_DIR / "results" / "images" / "predicted_parking.jpg"
)


def extract_features(image):
    """
    Extract HOG features using the exact settings
    used during model training.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (32, 64))

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return features


def main():

    print("SMART PARKING OCCUPANCY DETECTION")
    print("=" * 45)

    # STEP 1: Load the trained model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")

    # STEP 2: Load parking lot image
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(
            f"Cannot read image: {IMAGE_PATH}"
        )

    # Copy the image for drawing predictions
    output_image = image.copy()

    # STEP 3: Read parking-space coordinates
    tree = ET.parse(XML_PATH)
    root = tree.getroot()

    occupied = 0
    empty = 0
    predictions = []

    # STEP 4: Process each parking space
    for space in root.findall("space"):

        space_id = space.get("id")
        contour = space.find("contour")

        if contour is None:
            continue

        points = []

        for point in contour.findall("point"):

            x = float(point.get("x"))
            y = float(point.get("y"))

            points.append([x, y])

        if len(points) != 4:
            continue

        # Extract the individual parking-space image
        cropped = extract_parking_space(
            image, points
        )

        # STEP 5: Calculate HOG features
        features = extract_features(cropped)

        features = np.asarray(
            features, dtype=np.float32
        ).reshape(1, -1)

        # STEP 6: Predict occupied or empty
        prediction = int(model.predict(features)[0])

        predictions.append(prediction)

        if prediction == 1:
            occupied += 1
            color = (0, 0, 255)  # Red
            status = "OCCUPIED"

        else:
            empty += 1
            color = (0, 255, 0)  # Green
            status = "EMPTY"

        # STEP 7: Draw prediction on image
        polygon = np.array(
            points, dtype=np.int32
        )

        cv2.polylines(
            output_image,
            [polygon],
            True,
            color,
            2
        )

        # Write the space ID near the polygon center
        center = polygon.mean(axis=0).astype(int)

        cv2.putText(
            output_image,
            str(space_id),
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

        print(
            f"Space {space_id}: {status}"
        )

    # STEP 8: Calculate final statistics
    total = occupied + empty

    occupancy_rate = (
        100 * occupied / total if total else 0
    )

    print("\nPREDICTION RESULTS")
    print("-" * 45)
    print("Total parking spaces:", total)
    print("Predicted occupied:", occupied)
    print("Predicted available:", empty)
    print(f"Predicted occupancy rate: {occupancy_rate:.2f}%")

    # STEP 9: Add occupancy statistics to image
    cv2.rectangle(
        output_image,
        (10, 10),
        (400, 115),
        (25, 25, 25),
        -1
    )

    cv2.putText(
        output_image,
        f"Total Spaces: {total}",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output_image,
        f"Occupied: {occupied}",
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

    cv2.putText(
        output_image,
        f"Available: {empty}",
        (20, 98),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    # STEP 10: Save the prediction result
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not cv2.imwrite(
        str(OUTPUT_PATH), output_image
    ):
        raise RuntimeError(
            "Unable to save prediction image."
        )

    print("\nSaved prediction image to:")
    print(OUTPUT_PATH)

    # STEP 11: Display the image
    cv2.imshow(
        "Smart Parking - Predictions",
        output_image
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
