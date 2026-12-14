import cv2
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = BASE_DIR / "data/raw/parking_lot.jpg"
XML_PATH = BASE_DIR / "data/raw/parking_lot.xml"
OUTPUT_PATH = BASE_DIR / "results/images/parking_result.jpg"

# Load image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

# Load XML annotations
tree = ET.parse(XML_PATH)
root = tree.getroot()

occupied = 0
available = 0

# Draw each parking space
for space in root.findall("space"):

    status = space.get("occupied")

    contour = space.find("contour")
    if contour is None:
        continue

    points = []

    for point in contour.findall("point"):
        x = int(point.get("x"))
        y = int(point.get("y"))
        points.append([x, y])

    polygon = np.array(points, dtype=np.int32)

    if status == "1":
        color = (0, 0, 255)  # Red = occupied
        occupied += 1
    elif status == "0":
        color = (0, 255, 0)  # Green = available
        available += 1
    else:
        continue

    cv2.polylines(image, [polygon], True, color, 2)

# Display results
total = occupied + available

print("SMART PARKING DETECTION")
print("-----------------------")
print("Total Spaces:", total)
print("Occupied:", occupied)
print("Available:", available)

if total > 0:
    print(f"Occupancy Rate: {occupied / total * 100:.2f}%")

# Save output image
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(OUTPUT_PATH), image)

# Show image
cv2.imshow("Parking Lot Visualization", image)
cv2.waitKey(0)
cv2.destroyAllWindows()