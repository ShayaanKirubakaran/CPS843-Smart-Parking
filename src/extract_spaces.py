
import cv2
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path

# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_PATH = BASE_DIR / "data" / "raw" / "parking_lot.jpg"
XML_PATH = BASE_DIR / "data" / "raw" / "parking_lot.xml"

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OCCUPIED_DIR = OUTPUT_DIR / "occupied"
EMPTY_DIR = OUTPUT_DIR / "empty"

# All extracted parking spaces have the same size
TARGET_SIZE = (64, 128)


def order_points(points):
    """
    Order four polygon corners clockwise, starting
    from the approximate top-left corner.

    Returns:
    top-left, top-right, bottom-right, bottom-left
    """

    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("Exactly four corner points are required.")

    # Find the centre of the quadrilateral
    center = np.mean(points, axis=0)

    # Calculate the angle of each corner around the centre
    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0]
    )

    # Sort corners clockwise in image coordinates
    sorted_points = points[np.argsort(angles)]

    # Start at the approximate top-left corner
    start = np.argmin(
        sorted_points[:, 0] + sorted_points[:, 1]
    )

    ordered = np.roll(
        sorted_points,
        -start,
        axis=0
    )

    return ordered.astype(np.float32)


def extract_parking_space(image, points):
    """
    Extract and straighten a parking space using
    a perspective transformation.
    """

    source_points = order_points(points)

    width, height = TARGET_SIZE

    destination_points = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ],
        dtype=np.float32
    )

    # Calculate perspective transformation matrix
    matrix = cv2.getPerspectiveTransform(
        source_points,
        destination_points
    )

    # Apply transformation
    cropped_space = cv2.warpPerspective(
        image,
        matrix,
        TARGET_SIZE
    )

    return cropped_space


def main():

    # Create output directories
    OCCUPIED_DIR.mkdir(parents=True, exist_ok=True)
    EMPTY_DIR.mkdir(parents=True, exist_ok=True)

    # Load parking lot image
    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(
            f"Image not found: {IMAGE_PATH}"
        )

    # Read XML
    tree = ET.parse(XML_PATH)
    root = tree.getroot()

    occupied_count = 0
    empty_count = 0

    # Process each annotated parking space
    for space in root.findall("space"):

        space_id = space.get("id")
        status = space.get("occupied")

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

        # Extract the parking-space image
        cropped = extract_parking_space(
            image,
            points
        )

        # Save based on occupancy label
        if status == "1":

            output_path = (
                OCCUPIED_DIR / f"space_{space_id}.jpg"
            )

            occupied_count += 1

        elif status == "0":

            output_path = (
                EMPTY_DIR / f"space_{space_id}.jpg"
            )

            empty_count += 1

        else:
            continue

        cv2.imwrite(str(output_path), cropped)

    print("PARKING SPACE EXTRACTION")
    print("------------------------")
    print("Occupied Spaces:", occupied_count)
    print("Empty Spaces:", empty_count)
    print("Total Extracted:", occupied_count + empty_count)

    print("\nImages saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
