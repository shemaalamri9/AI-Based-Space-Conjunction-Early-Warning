# 
# Responsible students:
# - Wedian Dous – 2313771
#
# Description:
# This code prepares the satellite and space debris
# data collected from Space-Track before using it
# in the next stages of the project.
#
# Main tasks:
# 1. Read the raw TLE files.
# 2. Check and validate the TLE records.
# 3. Check orbital parameters and SGP4 propagation.
# 4. Remove invalid and duplicate records.
# 5. Extract the required orbital information.
# 6. Save the cleaned data as CSV files.
#
# Input: Raw TLE files.
# Output: Cleaned satellite and debris CSV files.
# 

from pathlib import Path
from math import degrees, pi, isfinite
from datetime import datetime, timezone
import csv
import argparse

from sgp4.api import Satrec
from sgp4.conveniences import sat_epoch_datetime


#Project folders and dataset settings
ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw" / "historical_gp"
PROCESSED_DIR = ROOT / "data" / "processed"

YEAR = 2026

DATASET_MONTHS = { "training": [1, 2, 6, 7], "testing": [8, 9, 10], "demo": [11] }

OBJECT_TYPES = { "satellites": "PAYLOAD", "debris": "DEBRIS" }

COLUMNS = [
    "norad_id",
    "object_name",
    "object_type",
    "epoch",
    "inclination_deg",
    "eccentricity",
    "raan_deg",
    "argument_of_perigee_deg",
    "mean_anomaly_deg",
    "mean_motion_rev_day",
    "bstar",
    "tle_line1",
    "tle_line2"
]


#Read TLE records
def read_tle(file_path):
    line1 = None
    with open(file_path, "r", encoding="utf-8-sig") as file:
        for raw_line in file:
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            if line.startswith("1 "):
                if line1 is not None:
                    yield line1, None
                line1 = line
            elif line.startswith("2 "):
                yield line1, line
                line1 = None
        if line1 is not None:
            yield line1, None


#Check TLE checksum
def valid_checksum(line):
    if line is None:
        return False
    if len(line) != 69:
        return False
    if not line[-1].isdigit():
        return False
    total = 0
    for char in line[:-1]:
        if char.isdigit():
            total += int(char)
        elif char == "-":
            total += 1
    return total % 10 == int(line[-1])


#Validate orbital parameters
def valid_orbit(satellite):
    parameters = [
        satellite.ecco,
        satellite.inclo,
        satellite.no_kozai,
        satellite.nodeo,
        satellite.argpo,
        satellite.mo,
        satellite.bstar
    ]
    if not all(isfinite(x) for x in parameters):
        return False
    if not 0 <= satellite.ecco < 1:
        return False
    if not 0 <= satellite.inclo <= pi:
        return False
    if satellite.no_kozai <= 0:
        return False
    return True


#Validate SGP4 propagation
def valid_propagation(satellite):
    error, position, velocity = satellite.sgp4(satellite.jdsatepoch, satellite.jdsatepochF)
    if error != 0:
        return False
    return all(isfinite(value) for value in position + velocity)


#Validate and parse TLE
def parse_tle(line1, line2):
    if not valid_checksum(line1):
        return None
    if not valid_checksum(line2):
        return None
    if line1[2:7] != line2[2:7]:
        return None
    try:
        satellite = Satrec.twoline2rv(line1, line2)
        if not valid_orbit(satellite):
            return None
        if not valid_propagation(satellite):
            return None
        return satellite
    except (ValueError, OverflowError):
        return None


#Extract orbital data
def extract_data(satellite, line1, line2, object_type, epoch):
    return {
        "norad_id": satellite.satnum,
        "object_name":
            f"NORAD {satellite.satnum}",
        "object_type": object_type,
        "epoch": epoch.isoformat(),
        "inclination_deg":
            degrees(satellite.inclo),
        "eccentricity":
            satellite.ecco,
        "raan_deg":
            degrees(satellite.nodeo),
        "argument_of_perigee_deg":
            degrees(satellite.argpo),
        "mean_anomaly_deg":
            degrees(satellite.mo),
        "mean_motion_rev_day":
            satellite.no_kozai * 1440 / (2 * pi),
        "bstar":
            satellite.bstar,
        "tle_line1": line1,
        "tle_line2": line2
    }

#Preprocess one monthly file
def preprocess_file(file_path, output_path, object_type, month):
    total = 0
    invalid = 0
    duplicates = 0
    outside_period = 0
    valid = 0
    unique_objects = set()
    seen_records = set()
    earliest_epoch = None
    latest_epoch = None
    print("\n" + "=" * 55)
    print("PROCESSING:", file_path.name)
    print("=" * 55)
    with open(output_path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
        writer.writeheader()
        for line1, line2 in read_tle(file_path):
            total += 1
            if total % 100000 == 0:
                print(f"Processed {total:,} records...", flush=True)
            satellite = parse_tle(line1, line2)
            if satellite is None:
                invalid += 1
                continue
            try:
                epoch = sat_epoch_datetime(satellite)
            except (ValueError, OverflowError):
                invalid += 1
                continue
            
            if (
                (month is not None and (epoch.year != YEAR or epoch.month != month))
                or epoch > datetime.now(timezone.utc)
            ):
                outside_period += 1
                continue
            
            record_key = (line1, line2)
            if record_key in seen_records:
                duplicates += 1
                continue
            seen_records.add(record_key)
            # Preserve different historical records
            row = extract_data(satellite, line1, line2, object_type, epoch)
            writer.writerow(row)
            unique_objects.add(satellite.satnum)
            valid += 1
            if (earliest_epoch is None or epoch < earliest_epoch):
                earliest_epoch = epoch
            if (latest_epoch is None or epoch > latest_epoch):
                latest_epoch = epoch
    print("\nFILE SUMMARY")
    print(f"Original records: {total:,}")
    print(f"Invalid records: {invalid:,}")
    print(f"Duplicate records: {duplicates:,}")
    print(f"Outside period: {outside_period:,}")
    print(f"Cleaned records: {valid:,}")
    print(f"Unique objects: {len(unique_objects):,}")
    print("Earliest epoch:", earliest_epoch)
    print("Latest epoch:", latest_epoch)
    print("Saved to:", output_path)
    return {
        "total": total,
        "invalid": invalid,
        "duplicates": duplicates,
        "outside_period": outside_period,
        "valid": valid,
        "objects": unique_objects
    }


#Dataset preprocessing pipeline
def preprocess_data(mode):
    months = DATASET_MONTHS[mode]
    output_dir = PROCESSED_DIR / mode

    required_files = [
        RAW_DIR / f"{name}_{YEAR}_{month:02d}.tle"
        for month in months
        for name in OBJECT_TYPES
    ]
    missing_files = [ path for path in required_files if not path.exists() ]
    if missing_files:
        print("Missing required files:")
        for path in missing_files:
            print(path)
        raise FileNotFoundError("Required dataset files are missing.")
    output_dir.mkdir(parents=True, exist_ok=True)
    totals = { "total": 0, "invalid": 0, "duplicates": 0, "outside_period": 0, "valid": 0 }
    satellite_ids = set()
    debris_ids = set()
    print("=" * 55)
    print("HISTORICAL DATA PREPROCESSING")
    print("=" * 55)
    print("Dataset mode:", mode.upper())
    print("Year:", YEAR)
    print("Months:", months)
    for month in months:
        for name, object_type in OBJECT_TYPES.items():
            input_path = (RAW_DIR / f"{name}_{YEAR}_{month:02d}.tle")
            output_path = (output_dir / f"cleaned_{name}_{YEAR}_{month:02d}.csv")
            result = preprocess_file(input_path, output_path, object_type, month)
            if result["valid"] == 0:
                raise ValueError(f"No valid records in {input_path.name}")
            for key in totals:
                totals[key] += result[key]
            if object_type == "PAYLOAD":
                satellite_ids.update(result["objects"])
            else:
                debris_ids.update(result["objects"])
    print("\n" + "=" * 55)
    print("FINAL DATASET SUMMARY")
    print("=" * 55)
    print("Dataset:", mode.upper())
    print(f"Original records: {totals['total']:,}")
    print(f"Invalid records: {totals['invalid']:,}")
    print(f"Duplicates removed: {totals['duplicates']:,}")
    print(f"Outside period: {totals['outside_period']:,}")
    print(f"Total cleaned records: {totals['valid']:,}")
    print(f"Unique satellites: {len(satellite_ids):,}")
    print(f"Unique debris: {len(debris_ids):,}")
    print(f"Total unique objects: " f"{len(satellite_ids | debris_ids):,}")
    print(f"Overlapping NORAD IDs: " f"{len(satellite_ids & debris_ids):,}")
    print("\nSaved to:", output_dir)
    print("\nPreprocessing completed successfully!")

#Preprocess live prediction data
def preprocess_inference():
    inference_dir = ROOT / 'data' / 'inference'
    output_dir = inference_dir / 'processed'
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, object_type in OBJECT_TYPES.items():
        input_path = inference_dir / 'raw' / f'gp_{name}.tle'
        if not input_path.is_file():
            raise FileNotFoundError(input_path)
        output_path = output_dir / f'cleaned_{name}.csv'
        temporary_path = output_path.with_suffix('.tmp')
        result = preprocess_file(input_path, temporary_path, object_type, None)
        if not result['valid']:
            raise ValueError(f'No valid TLEs: {input_path}')
        temporary_path.replace(output_path)

#Run program
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["training", "testing", "demo", "inference"],
        default="training"
    )
    args = parser.parse_args()
    if args.mode == "inference":
        preprocess_inference()
    else:
        preprocess_data(args.mode)
