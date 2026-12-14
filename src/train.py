
import cv2
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from skimage.feature import hog
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -------------------------------------------------
# Project paths
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "data" / "processed" / "dataset"
CSV_PATH = DATASET_DIR / "labels.csv"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# -------------------------------------------------
# Extract HOG features from a parking-space image
# -------------------------------------------------

def extract_features(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Cannot read image: {image_path}"
        )

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Resize all images to the same dimensions
    gray = cv2.resize(gray, (32, 64))

    # Extract Histogram of Oriented Gradients
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return features


# -------------------------------------------------
# Evaluate a trained classifier
# -------------------------------------------------

def evaluate_model(name, model, X, y):

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(
        y, predictions, zero_division=0
    )
    recall = recall_score(
        y, predictions, zero_division=0
    )
    f1 = f1_score(
        y, predictions, zero_division=0
    )

    print(f"\n{name}")
    print("-" * 45)
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1 Score:  {f1 * 100:.2f}%")

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


def main():

    print("SMART PARKING - MODEL TRAINING")
    print("=" * 45)

    # STEP 1: Read the dataset metadata
    df = pd.read_csv(CSV_PATH)

    required_columns = {
        "filename", "label", "day",
        "weather", "source_image"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "labels.csv is missing required columns"
        )

    print("Total samples:", len(df))

    # STEP 2: Convert images into HOG feature vectors
    X = []
    y = []
    valid_rows = []

    print("\nExtracting HOG features...")

    for index, row in df.iterrows():

        image_path = DATASET_DIR / row["filename"]

        features = extract_features(image_path)

        X.append(features)
        y.append(int(row["label"]))
        valid_rows.append(index)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)

    df = df.loc[valid_rows].reset_index(drop=True)

    # Images from the same acquisition day stay together
    groups = df["day"].astype(str).to_numpy()

    if len(set(groups)) < 5:
        raise ValueError(
            "Not enough acquisition days for splitting."
        )

    print("Feature matrix shape:", X.shape)

    # STEP 3: Separate training and test data
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_val_idx, test_idx = next(
        first_split.split(X, y, groups)
    )

    # STEP 4: Separate training and validation data
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=RANDOM_STATE
    )

    relative_train_idx, relative_val_idx = next(
        second_split.split(
            X[train_val_idx],
            y[train_val_idx],
            groups[train_val_idx]
        )
    )

    train_idx = train_val_idx[relative_train_idx]
    val_idx = train_val_idx[relative_val_idx]

    X_train = X[train_idx]
    X_val = X[val_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    # Verify both classes appear in every split
    for name, labels in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test)
    ]:
        if len(np.unique(labels)) < 2:
            raise ValueError(
                f"{name} split contains only one class. "
                "Change RANDOM_STATE and rerun."
            )

    print("\nDataset split:")
    print("Training:", len(X_train))
    print("Validation:", len(X_val))
    print("Testing:", len(X_test))

    # Save exact split assignments for reproducibility
    df["split"] = ""

    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "validation"
    df.loc[test_idx, "split"] = "test"

    df.to_csv(
        RESULTS_DIR / "dataset_splits.csv",
        index=False
    )

    # STEP 5: Define both classifiers
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            )
        ),

        "Linear SVM": make_pipeline(
            StandardScaler(),
            LinearSVC(
                max_iter=5000,
                random_state=RANDOM_STATE
            )
        )
    }

    validation_results = []
    trained_models = {}

    # STEP 6: Train and validate each model
    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        trained_models[name] = model

        result = evaluate_model(
            name, model, X_val, y_val
        )

        validation_results.append(result)

    # STEP 7: Select best model using validation F1
    validation_df = pd.DataFrame(
        validation_results
    )

    validation_df.to_csv(
        RESULTS_DIR / "validation_results.csv",
        index=False
    )

    best_row = validation_df.sort_values(
        "F1", ascending=False
    ).iloc[0]

    best_name = best_row["Model"]
    best_model = trained_models[best_name]

    print("\nBEST VALIDATION MODEL:", best_name)

    # STEP 8: Evaluate both models on held-out test data
    # Test data has not been used for model selection
    print("\nFINAL TEST RESULTS")
    print("=" * 45)

    test_results = []

    for name, model in trained_models.items():

        result = evaluate_model(
            name, model, X_test, y_test
        )

        test_results.append(result)

    test_df = pd.DataFrame(test_results)

    test_df.to_csv(
        RESULTS_DIR / "test_results.csv",
        index=False
    )

    # STEP 9: Inspect predictions from selected model
    predictions = best_model.predict(X_test)

    print("\nSelected model classification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Empty", "Occupied"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # STEP 10: Save trained models
    for name, model in trained_models.items():

        filename = (
            "logistic_regression.joblib"
            if name == "Logistic Regression"
            else "linear_svm.joblib"
        )

        joblib.dump(model, MODELS_DIR / filename)

    joblib.dump(
        best_model,
        MODELS_DIR / "best_model.joblib"
    )

    print("\nModels saved to:", MODELS_DIR)
    print("Results saved to:", RESULTS_DIR)
    print("\nTRAINING COMPLETE!")


if __name__ == "__main__":
    main()
