
import cv2
import csv
import hashlib
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from extract_spaces import extract_parking_space

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = BASE_DIR / "data" / "raw" / "UFPR04"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "dataset"
CSV_PATH = OUTPUT_DIR / "labels.csv"

# Limit the initial experiment
MAX_IMAGES = 180
MAX_IMAGES_PER_DAY = 15


def get_image_path(xml_path):
    """Find the JPEG matching an XML annotation."""

    for extension in [".jpg", ".JPG", ".jpeg", ".JPEG"]:
        candidate = xml_path.with_suffix(extension)

        if candidate.exists():
            return candidate

    return None


def select_images():
    """Select images across different dates."""

    groups = defaultdict(list)

    for xml_path in sorted(SOURCE_DIR.rglob("*.xml")):

        image_path = get_image_path(xml_path)

        if image_path is None:
            continue

        # PKLot folders normally use the acquisition date
        day = xml_path.parent.name
        weather = next(
            (
                part for part in xml_path.parts
                if part.lower() in ["sunny", "cloudy", "rainy"]
            ),
            "unknown"
        )

        groups[(weather, day)].append(
            (image_path, xml_path, day, weather)
        )

    selected = []

    # Round-robin selection across acquisition days
    for index in range(MAX_IMAGES_PER_DAY):

        for group_key in sorted(groups):

            images = groups[group_key]

            if index < len(images):
                selected.append(images[index])

                if len(selected) >= MAX_IMAGES:
                    return selected

    return selected


def main():

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {SOURCE_DIR}"
        )

    selected = select_images()

    if not selected:
        raise RuntimeError(
            "No matching JPG and XML files found."
        )

    records = []
    successful_images = 0
    occupied_count = 0
    empty_count = 0

    for image_path, xml_path, day, weather in selected:

        image = cv2.imread(str(image_path))

        if image is None:
            print("Skipping unreadable image:", image_path)
            continue

        root = ET.parse(xml_path).getroot()

        # Unique ID based on original source path
        relative_name = str(
            image_path.relative_to(SOURCE_DIR)
        )

        image_id = hashlib.sha256(
            relative_name.encode("utf-8")
        ).hexdigest()[:16]

        successful_images += 1

        for space in root.findall("space"):

            label = space.get("occupied")
            contour = space.find("contour")

            if label not in ("0", "1") or contour is None:
                continue

            points = [
                [float(p.get("x")), float(p.get("y"))]
                for p in contour.findall("point")
            ]

            if len(points) != 4:
                continue

            cropped = extract_parking_space(
                image, points
            )

            category = (
                "occupied" if label == "1" else "empty"
            )

            target_dir = OUTPUT_DIR / category
            target_dir.mkdir(
                parents=True, exist_ok=True
            )

            filename = (
                f"{image_id}_space_{space.get('id')}.jpg"
            )

            output_path = target_dir / filename

            if not cv2.imwrite(str(output_path), cropped):
                raise RuntimeError(
                    f"Could not save {output_path}"
                )

            records.append({
                "filename": str(
                    output_path.relative_to(OUTPUT_DIR)
                ),
                "label": int(label),
                "day": day,
                "weather": weather,
                "source_image": relative_name
            })

            if label == "1":
                occupied_count += 1
            else:
                empty_count += 1

    # Save metadata for model training
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        CSV_PATH, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "label",
                "day",
                "weather",
                "source_image"
            ]
        )

        writer.writeheader()
        writer.writerows(records)

    print("\nDATASET PREPARATION COMPLETE")
    print("----------------------------")
    print("Full images processed:", successful_images)
    print("Occupied samples:", occupied_count)
    print("Empty samples:", empty_count)
    print("Total samples:", len(records))
    print("Acquisition days:", len({
        (r["weather"], r["day"]) for r in records
    }))
    print("Metadata saved:", CSV_PATH)


if __name__ == "__main__":
    main()
