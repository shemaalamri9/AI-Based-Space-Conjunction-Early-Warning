# 
# Responsible students:
# - Shimaa Alamri – 2312502
#
# Description:
# This code runs the live prediction system by calling
# each Python file in the correct order.
#
# Main tasks:
# 1. Read and check prediction settings.
# 2. Run data preprocessing and orbital propagation.
# 3. Detect, classify and predict conjunction risks.
# 4. Generate alerts and report execution time.
#
# Input: Satellite count, debris count and hours.
# Output: Prediction and alert files for the dashboard.
#

from pathlib import Path
import subprocess
import sys
import argparse
import time

#Project folders.
ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"


#Run a Python file and stop if it fails.
def run_file(filename, arguments=None):
    if arguments is None:
        arguments = []

    print("\nRunning:", filename, flush=True)

    subprocess.run(
        [sys.executable, str(SRC_DIR / filename)] + arguments,
        check=True,
        cwd=ROOT
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--satellites", type=int, default=100)
    parser.add_argument("--debris", type=int, default=200)
    parser.add_argument("--hours", type=int, default=2)

    args = parser.parse_args()

    if args.satellites <= 0 or args.debris <= 0 or args.hours <= 0:
        parser.error("Prediction settings must be positive")
    if args.hours > 24:
        parser.error("Prediction hours must not exceed 24")

    start_time = time.time()

    print("AI-Based Early Warning and Risk Prioritization System")
    print("Mode: Inference")

    # Step 1: Clean the latest orbital data.
    run_file(
        "data_preprocessing.py",
        ["--mode", "inference"]
    )

    # Step 2: Prepare objects and prediction times.
    propagation_arguments = [
        "--mode", "inference",
        "--satellites", str(args.satellites),
        "--debris", str(args.debris),
        "--hours", str(args.hours)
    ]
    run_file("orbital_propagation.py", propagation_arguments)

    # Step 3: Detect and refine close approaches.
    run_file("conjunction_detection.py", ["--mode","inference"])
    # Step 4: Validate and classify conjunctions.
    run_file("risk_classification.py", ["--mode","inference"])
    # Step 5: Predict risk using the saved model.
    run_file("risk_prediction.py", ["--mode","inference"])
    # Step 6: Generate local alerts and dashboard data.
    run_file("alert_generation.py")
    print("Prediction and alert generation completed.")

    print("\nSystem execution completed successfully.")
    print("Execution time:", round(time.time() - start_time, 2), "seconds")


if __name__ == "__main__":
    main()