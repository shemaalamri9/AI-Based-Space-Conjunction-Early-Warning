#
# Responsible students:
# -
#
# Description:
# This code prepares orbital data and uses SGP4 to
# calculate satellite and debris positions and velocities.
#
# Main tasks:
# 1. Load cleaned orbital data.
# 2. Select recent and suitable TLE records.
# 3. Remove overlapping object IDs.
# 4. Generate prediction times.
# 5. Calculate and validate SGP4 results.
# 6. Prepare data for conjunction detection.
#
# Input: Cleaned satellite and debris CSV files.
# Output: Propagation summary, selected objects,
#         and prediction settings.
# 

from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse

import pandas as pd
import numpy as np

from sgp4.api import Satrec, SatrecArray, jday


#Project folders
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = ROOT / "outputs"

YEAR = 2026

DATASET_MONTHS = {'training': [1, 2, 6, 7], 'testing': [8, 9, 10], 'demo': [11]}


#Prediction parameters
PREDICTION_HOURS = 24

TIME_STEP_SECONDS = 30

MAX_EPOCH_AGE_DAYS = 3

MIN_MEAN_MOTION = 11.25
MAX_MEAN_MOTION = 17

MAX_ECCENTRICITY = 0.1


#Load monthly orbital data
def load_monthly_data(mode, month):
    folder = DATA_DIR / mode
    satellite_file = folder / f'cleaned_satellites_{YEAR}_{month:02d}.csv'
    debris_file = folder / f'cleaned_debris_{YEAR}_{month:02d}.csv'
    if not satellite_file.exists():
        raise FileNotFoundError(satellite_file)
    if not debris_file.exists():
        raise FileNotFoundError(debris_file)
    columns = [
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
    satellites = pd.read_csv(satellite_file, usecols=columns)
    debris = pd.read_csv(debris_file, usecols=columns)
    for df in [satellites, debris]:
        df['epoch'] = pd.to_datetime(df['epoch'], format='ISO8601', utc=True)
    print("\n" + "=" * 55)
    print(f"MONTHLY DATA: {YEAR}-{month:02d}")
    print("=" * 55)
    print(f"Satellite records: {len(satellites):,}")
    print(f"Debris records: {len(debris):,}")
    return satellites, debris


#Generate historical prediction windows
def generate_prediction_windows(
    satellites,
    debris,
    month
):
    month_start = datetime(YEAR, month, 1, tzinfo=timezone.utc)
    if month == 12:
        month_end = datetime(YEAR + 1, 1, 1, tzinfo=timezone.utc)
    else:
        month_end = datetime(YEAR, month + 1, 1, tzinfo=timezone.utc)
    
    earliest_epoch = max(satellites['epoch'].min(), debris['epoch'].min(), month_start)
    latest_epoch = min(satellites['epoch'].max(), debris['epoch'].max(), month_end)
    
    first_start = (earliest_epoch + timedelta(days=MAX_EPOCH_AGE_DAYS)).ceil('D')
    windows = []
    current = first_start
    while (
        current
        + timedelta(hours=PREDICTION_HOURS)
        <= latest_epoch
    ):
        windows.append(current.to_pydatetime())
        current += timedelta(hours=PREDICTION_HOURS)
    return windows


#Select the latest eligible TLE
def select_objects(
    df,
    count=None,
    start_time=None
):
    if start_time is None:
        raise ValueError(
            "Prediction start time is required."
        )
    if not pd.api.types.is_datetime64_any_dtype(
        df["epoch"]
    ):
        df = df.copy()
        df['epoch'] = pd.to_datetime(df['epoch'], format='ISO8601', utc=True)
    earliest_epoch = start_time - timedelta(days=MAX_EPOCH_AGE_DAYS)
    
    eligible = df[(df['epoch'] >= earliest_epoch) & (df['epoch'] <= start_time)].copy()
    
    eligible = eligible.sort_values('epoch', ascending=False, kind='stable')
    eligible = eligible.drop_duplicates(subset=['norad_id'], keep='first')
    
    eligible = eligible[
        (
            eligible["mean_motion_rev_day"]
            >= MIN_MEAN_MOTION
        )
        & (
            eligible["mean_motion_rev_day"]
            <= MAX_MEAN_MOTION
        )
        & (
            eligible["eccentricity"]
            < MAX_ECCENTRICITY
        )
    ].copy()

    if count is not None and len(eligible) > count:
        eligible = eligible.sample(n=count, random_state=42)
    return eligible.reset_index(drop=True)


#Remove overlapping object IDs
def remove_overlaps(satellites, debris):
    overlapping_ids = set(satellites['norad_id']) & set(debris['norad_id'])
    satellites = satellites[~satellites['norad_id'].isin(overlapping_ids)]
    debris = debris[~debris['norad_id'].isin(overlapping_ids)]
    return (satellites.reset_index(drop=True), debris.reset_index(drop=True))


#Generate prediction timestamps
def generate_timestamps(
    start_time,
    prediction_hours=PREDICTION_HOURS
):
    end_time = start_time + timedelta(hours=prediction_hours)
    timestamps = []
    current = start_time
    while current <= end_time:
        timestamps.append(current)
        current += timedelta(seconds=TIME_STEP_SECONDS)
    return timestamps


#Create SGP4 orbital objects
def create_satrec_array(objects):
    records = [
        Satrec.twoline2rv(line1, line2)
        for line1, line2 in zip(
            objects["tle_line1"],
            objects["tle_line2"]
        )
    ]
    return SatrecArray(records)


#Propagate positions and velocities
def propagate_at_time(records, time):
    jd, fr = jday(
        time.year,
        time.month,
        time.day,
        time.hour,
        time.minute,
        time.second
        + time.microsecond / 1000000
    )
    errors, positions, velocities = records.sgp4(np.array([jd]), np.array([fr]))
    return (errors[:, 0], positions[:, 0], velocities[:, 0])


#Validate propagation results
def valid_predictions(
    errors,
    positions,
    velocities
):
    return (errors == 0) & np.isfinite(positions).all(axis=1) & np.isfinite(velocities).all(axis=1)


#Prepare one prediction window
def prepare_window(
    satellites,
    debris,
    start_time,
    satellite_count=None,
    debris_count=None
):
    selected_satellites = select_objects(satellites, satellite_count, start_time)
    selected_debris = select_objects(debris, debris_count, start_time)
    selected_satellites, selected_debris = remove_overlaps(selected_satellites, selected_debris)
    return selected_satellites, selected_debris


#Historical propagation pipeline
def run_propagation(mode):
    months = DATASET_MONTHS[mode]
    output_folder = OUTPUT_DIR / mode
    output_folder.mkdir(parents=True, exist_ok=True)
    summary = []
    total_windows = 0
    total_success = 0
    total_failed = 0
    print("=" * 55)
    print("HISTORICAL ORBITAL PROPAGATION")
    print("=" * 55)
    print("Dataset:", mode.upper())
    print("Months:", months)
    print("Prediction hours:", PREDICTION_HOURS)
    print("Time step:", TIME_STEP_SECONDS)
    print("Maximum TLE age:", MAX_EPOCH_AGE_DAYS)
    for month in months:
        satellites, debris = load_monthly_data(mode, month)
        windows = generate_prediction_windows(satellites, debris, month)
        print("Available prediction windows:", len(windows))
        for start_time in windows:
            selected_satellites, selected_debris = prepare_window(satellites, debris, start_time)
            if (
                selected_satellites.empty
                or selected_debris.empty
            ):
                print("Skipped window:", start_time)
                continue
            satellite_records = create_satrec_array(selected_satellites)
            debris_records = create_satrec_array(selected_debris)
            timestamps = generate_timestamps(start_time)
            print("\n" + "-" * 55)
            print("Prediction start:", start_time)
            print("Satellites:", len(selected_satellites))
            print("Debris:", len(selected_debris))
            print('Possible pairs:', len(selected_satellites) * len(selected_debris))

            sat_errors, sat_positions, sat_velocities = (
                propagate_at_time(
                    satellite_records,
                    start_time
                )
            )
            deb_errors, deb_positions, deb_velocities = (
                propagate_at_time(
                    debris_records,
                    start_time
                )
            )
            sat_valid = valid_predictions(sat_errors, sat_positions, sat_velocities)
            deb_valid = valid_predictions(deb_errors, deb_positions, deb_velocities)
            successful = int(sat_valid.sum()) + int(deb_valid.sum())
            failed = int((~sat_valid).sum()) + int((~deb_valid).sum())
            total_windows += 1
            total_success += successful
            total_failed += failed
            print("Successful propagations:", successful)
            print("Failed propagations:", failed)
            print('Planned timestamps:', len(timestamps))
            summary.append({
                "prediction_start":
                    start_time.isoformat(),
                "prediction_end":
                    (
                        start_time
                        + timedelta(
                            hours=PREDICTION_HOURS
                        )
                    ).isoformat(),
                "satellites":
                    len(selected_satellites),
                "debris":
                    len(selected_debris),
                "possible_pairs":
                    len(selected_satellites)
                    * len(selected_debris),
                "timestamps":
                    len(timestamps),
                "successful_at_start":
                    successful,
                "failed_at_start":
                    failed
            })
        del satellites
        del debris
    summary_df = pd.DataFrame(summary)
    output_file = output_folder / 'propagation_summary.csv'
    summary_df.to_csv(output_file, index=False)
    print("\n" + "=" * 55)
    print("FINAL PROPAGATION SUMMARY")
    print("=" * 55)
    print("Prediction windows:", total_windows)
    print('Successful initial propagations:', f'{total_success:,}')
    print('Failed initial propagations:', f'{total_failed:,}')
    print("Saved to:", output_file)
    print("\nPropagation preparation completed!")


#Prepare live prediction
def prepare_inference(satellite_count=100, debris_count=200, hours=2):
    input_dir = ROOT / 'data' / 'inference' / 'processed'
    output_dir = OUTPUT_DIR / 'inference'
    output_dir.mkdir(parents=True, exist_ok=True)

    satellites = pd.read_csv(input_dir / 'cleaned_satellites.csv')
    debris = pd.read_csv(input_dir / 'cleaned_debris.csv')
    start_time = datetime.now(timezone.utc).replace(microsecond=0)
    selected_satellites, selected_debris = prepare_window(
        satellites, debris, start_time, satellite_count, debris_count
    )
    if selected_satellites.empty or selected_debris.empty:
        raise ValueError('No eligible recent TLEs; download fresh GP data.')

    selected = pd.concat([selected_satellites, selected_debris], ignore_index=True)
    selected.to_csv(output_dir / 'selected_objects.csv', index=False)
    import json
    settings = dict(
        prediction_start=start_time.isoformat(),
        prediction_end=(start_time + timedelta(hours=hours)).isoformat(),
        hours=hours,
        satellites=len(selected_satellites),
        debris=len(selected_debris),
        time_step_seconds=TIME_STEP_SECONDS
    )
    (output_dir / 'prediction_settings.json').write_text(json.dumps(settings, indent=2))
    print(settings, flush=True)


#Run program
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["training", "testing", "demo", "inference"],
        default="training"
    )
    parser.add_argument("--satellites",type=int,default=100)
    parser.add_argument("--debris",type=int,default=200)
    parser.add_argument("--hours",type=int,default=2)
    args = parser.parse_args()
    if min(args.satellites, args.debris, args.hours) < 1 or args.hours > 24:
        parser.error("Positive counts and 1–24 hours required")
    if args.mode == "inference":
        prepare_inference(args.satellites, args.debris, args.hours)
    else:
        run_propagation(args.mode)
