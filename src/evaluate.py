
import cv2
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.feature import hog
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "data" / "processed" / "dataset"
SPLITS_PATH = BASE_DIR / "results" / "dataset_splits.csv"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
ERRORS_DIR = RESULTS_DIR / "images" / "errors"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
ERRORS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Linear SVM": "linear_svm.joblib"
}


# --------------------------------------------------
# Extract HOG features
# Must match train.py exactly
# --------------------------------------------------

def extract_features(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Cannot read image: {image_path}"
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (32, 64))

    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )


# --------------------------------------------------
# Calculate classification metrics
# Class 1 means OCCUPIED
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1": f1_score(
            actual, predicted, zero_division=0
        )
    }


# --------------------------------------------------
# Save examples of incorrect predictions
# --------------------------------------------------

def save_errors(df, actual, predicted):

    errors = df.copy()
    errors["actual"] = actual
    errors["predicted"] = predicted

    errors = errors[
        errors["actual"] != errors["predicted"]
    ].copy()

    errors.to_csv(
        RESULTS_DIR / "classification_errors.csv",
        index=False
    )

    # Save up to 12 misclassified images
    for index, (_, row) in enumerate(
        errors.head(12).iterrows(), start=1
    ):

        image_path = DATASET_DIR / row["filename"]
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        # Enlarge so errors are easier to inspect
        image = cv2.resize(
            image, (160, 320),
            interpolation=cv2.INTER_NEAREST
        )

        actual_name = (
            "occupied" if row["actual"] == 1 else "empty"
        )

        predicted_name = (
            "occupied" if row["predicted"] == 1 else "empty"
        )

        filename = (
            f"error_{index:02d}_"
            f"actual_{actual_name}_"
            f"predicted_{predicted_name}.jpg"
        )

        cv2.imwrite(
            str(ERRORS_DIR / filename),
            image
        )

    print("Misclassified samples:", len(errors))
    print("Error examples saved to:", ERRORS_DIR)


def main():

    print("SMART PARKING - MODEL EVALUATION")
    print("=" * 45)

    # STEP 1: Load saved train/validation/test split
    df = pd.read_csv(SPLITS_PATH)

    required = {
        "filename", "label", "day",
        "weather", "source_image", "split"
    }

    if not required.issubset(df.columns):
        raise ValueError(
            "dataset_splits.csv is missing columns."
        )

    # Check that no source image is in multiple splits
    source_overlap = (
        df.groupby("source_image")["split"]
        .nunique()
        .gt(1)
        .any()
    )

    if source_overlap:
        raise ValueError(
            "Data leakage: source image crosses splits."
        )

    # Check that acquisition days do not cross splits
    day_overlap = (
        df.groupby("day")["split"]
        .nunique()
        .gt(1)
        .any()
    )

    if day_overlap:
        raise ValueError(
            "Data leakage: acquisition day crosses splits."
        )

    print("Split leakage checks: PASSED")

    test_df = df[df["split"] == "test"].copy()

    if test_df.empty:
        raise ValueError("No test samples found.")

    print("Test samples:", len(test_df))

    # STEP 2: Extract test image features
    print("\nExtracting test HOG features...")

    X_test = np.asarray(
        [
            extract_features(DATASET_DIR / filename)
            for filename in test_df["filename"]
        ],
        dtype=np.float32
    )

    y_test = test_df["label"].astype(int).to_numpy()

    # STEP 3: Load models and evaluate
    all_results = {}
    all_predictions = {}

    for model_name, model_file in MODEL_FILES.items():

        model = joblib.load(
            MODELS_DIR / model_file
        )

        predictions = model.predict(X_test)

        all_predictions[model_name] = predictions

        metrics = calculate_metrics(
            y_test, predictions
        )

        all_results[model_name] = metrics

        print(f"\n{model_name}")
        print("-" * 45)

        for metric, value in metrics.items():
            print(f"{metric}: {value * 100:.2f}%")

    # STEP 4: Save classifier comparison table
    comparison_df = pd.DataFrame(
        all_results
    ).T

    comparison_df.to_csv(
        RESULTS_DIR / "model_comparison.csv"
    )

    # STEP 5: Plot classifier comparison
    ax = comparison_df.mul(100).plot(
        kind="bar",
        figsize=(10, 6),
        rot=0
    )

    ax.set_title("Parking Occupancy Classifier Comparison")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Metric")

    plt.tight_layout()
    plt.savefig(
        GRAPHS_DIR / "model_comparison.png",
        dpi=300
    )
    plt.close()

    # STEP 6: Use the previously selected best model
    best_model = joblib.load(
        MODELS_DIR / "best_model.joblib"
    )

    best_predictions = best_model.predict(X_test)

    # STEP 7: Confusion matrix
    cm = confusion_matrix(
        y_test, best_predictions,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Empty", "Occupied"]
    )

    display.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title("Best Model - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        GRAPHS_DIR / "confusion_matrix.png",
        dpi=300
    )
    plt.close()

    print("\nConfusion Matrix:")
    print(cm)

    # STEP 8: Evaluate model by weather
    weather_results = []

    test_df["prediction"] = best_predictions

    for weather, group in test_df.groupby("weather"):

        actual = group["label"].to_numpy()
        predicted = group["prediction"].to_numpy()

        metrics = calculate_metrics(
            actual, predicted
        )

        metrics["Weather"] = weather
        metrics["Samples"] = len(group)

        weather_results.append(metrics)

    weather_df = pd.DataFrame(weather_results)

    weather_df.to_csv(
        RESULTS_DIR / "weather_results.csv",
        index=False
    )

    print("\nPERFORMANCE BY WEATHER")
    print("-" * 45)

    for _, row in weather_df.iterrows():
        print(
            f"{row['Weather']}: "
            f"{row['Accuracy'] * 100:.2f}% "
            f"accuracy ({int(row['Samples'])} samples)"
        )

    # STEP 9: Plot weather accuracy
    if not weather_df.empty:

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.bar(
            weather_df["Weather"],
            weather_df["Accuracy"] * 100
        )

        ax.set_title("Classification Accuracy by Weather")
        ax.set_xlabel("Weather Condition")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            GRAPHS_DIR / "weather_accuracy.png",
            dpi=300
        )
        plt.close()

    # STEP 10: Save classification errors
    save_errors(
        test_df, y_test, best_predictions
    )

    print("\nEVALUATION COMPLETE!")
    print("Graphs saved to:", GRAPHS_DIR)
    print("Tables saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
