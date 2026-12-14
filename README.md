# Smart Parking Space Occupancy Detection

**CPS 843 – Introduction to Computer Vision**

## Project Overview

This project uses computer vision and machine learning to identify parking spaces as occupied or empty from still images of parking lots.

The system uses predefined parking space coordinates from XML annotations and predicts occupancy using Histogram of Oriented Gradients (HOG) features and a trained machine learning classifier.

The application displays red outlines for occupied parking spaces and green outlines for available parking spaces.

## Technologies

- Python
- OpenCV
- NumPy
- scikit-image
- scikit-learn
- Matplotlib
- Pandas
- joblib

## Dataset

The project uses the PKLot dataset, specifically the UFPR04 parking lot.

The experiment used:

- 180 full parking lot photographs
- 4,585 labelled parking space samples
- 45 days of samples
- Sunny, cloudy, and rainy conditions

Dataset: https://web.inf.ufpr.br/vri/databases/parking-lot-database/

## Methodology

1. Load parking lot images and their XML annotations.
2. Extract individual parking spaces using perspective transformations.
3. Normalize parking-space images and extract HOG features.
4. Train Logistic Regression and Linear SVM classifiers.
5. Evaluate both classifiers on a held-out test dataset.
6. Use the selected classifier to predict parking-space occupancy.
7. Display and save annotated parking lot images.

## Installation

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

## Running the Application

Run the main application:

```bash
python main.py
```

The application loads the sample parking lot photograph and its XML coordinates, predicts the occupancy status of each annotated space, and saves the result to:

`results/images/predicted_parking.jpg`

The sample image and its matching XML annotation should be placed in `data/raw/` as `parking_lot.jpg` and `parking_lot.xml`.

## Experimental Results

| Metric | Logistic Regression | Linear SVM |
|---|---:|---:|
| Accuracy | 97.98% | 96.14% |
| Precision | 99.85% | 99.40% |
| Recall | 97.03% | 94.62% |
| F1-score | 98.42% | 96.95% |

The test dataset contained 1,088 labelled parking-space samples. Logistic Regression achieved the highest accuracy.

### Weather Performance

| Weather | Accuracy |
|---|---:|
| Cloudy | 96.43% |
| Rainy | 99.32% |
| Sunny | 97.18% |

## Limitations

The application requires predefined parking space coordinates and does not automatically locate parking spaces or detect every car in the photograph.

Some small, distant, or partially obscured vehicles may be incorrectly classified. The reported accuracy applies to the evaluated PKLot UFPR04 dataset and does not establish performance on unrelated parking lots.

## Project Files

- `main.py` — Main application entry point
- `src/visualize.py` — Ground-truth annotation visualization
- `src/extract_spaces.py` — Individual parking-space extraction
- `src/prepare_dataset.py` — Training dataset preparation
- `src/train.py` — Classifier training
- `src/predict.py` — Automatic occupancy prediction
- `src/evaluate.py` — Model evaluation and graph generation

## References

PKLot Dataset, Federal University of Paraná.

This project was developed for CPS 843 – Introduction to Computer Vision.