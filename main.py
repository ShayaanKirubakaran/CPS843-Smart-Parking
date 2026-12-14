
from pathlib import Path
import sys

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Allow importing Python files from src/
sys.path.insert(0, str(BASE_DIR / "src"))

from predict import main as run_prediction


def main():
    print("=" * 50)
    print("SMART PARKING SPACE OCCUPANCY DETECTION")
    print("CPS 843 - Introduction to Computer Vision")
    print("=" * 50)

    # Run the parking detection application
    run_prediction()


if __name__ == "__main__":
    main()
