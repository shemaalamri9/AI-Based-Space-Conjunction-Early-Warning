# 
# Responsible students:
# - Shimaa Alamri – 2312502
#
# Description:
# This code detects possible close approaches between
# satellites and space debris using SGP4 predictions.
#
# Main tasks:
# 1. Find nearby objects using KD-Tree.
# 2. Select possible conjunctions.
# 3. Refine the closest distance and time (TCA).
# 4. Assign distance-based risk levels.
# 5. Flag cases that need review and save results.
#
# Input: Cleaned orbital data and prediction settings.
# Output: Conjunction CSV files and JSON summaries.
# Modes: Training, testing, and live prediction.
# 

import argparse
import csv
import json
import heapq
import time
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.optimize import minimize_scalar
from sgp4.api import Satrec, jday
from orbital_propagation import load_monthly_data, generate_prediction_windows, prepare_window, generate_timestamps, create_satrec_array, propagate_at_time, valid_predictions, DATASET_MONTHS, TIME_STEP_SECONDS, PREDICTION_HOURS

ROOT = Path(__file__).resolve().parent.parent

SCREENING_DISTANCE = 260.0

LOW_LIMIT = 10000

SPEED_BOUND = 17.0  

COLUMNS = [
    'satellite_id',
    'debris_id',
    'prediction_start',
    'coarse_distance_km',
    'coarse_tca',
    'min_separation_km',
    'tca',
    'time_to_tca_minutes',
    'relative_speed_km_s',
    'distance_improvement_km',
    'boundary_minimum',
    'refinement_window_boundary',
    'optimization_success',
    'satellite_inclination_deg',
    'debris_inclination_deg',
    'inclination_difference_deg',
    'satellite_eccentricity',
    'debris_eccentricity',
    'satellite_mean_motion',
    'debris_mean_motion',
    'satellite_epoch',
    'debris_epoch',
    'requires_review',
    'risk_level',
]

#Keep a limited random sample without storing every record.
def keep_sample(sample, record, number, rng, limit):
    item = (-float(rng.random()), number, record)
    if len(sample) < limit:
        heapq.heappush(sample, item)
    elif item > sample[0]:
        heapq.heapreplace(sample, item)


#Estimate the closest distance assuming constant relative velocity.
def estimate_distance(relative_position, relative_velocity):
    # Row-wise dot products; keep the original numerical calculation.
    speed_squared = np.einsum('ij,ij->i', relative_velocity, relative_velocity)
    position_velocity_dot = np.einsum('ij,ij->i', relative_position, relative_velocity)
    time_offset = -position_velocity_dot / np.maximum(speed_squared, 1e-20)
    half_step = TIME_STEP_SECONDS / 2
    time_offset = np.clip(time_offset, -half_step, half_step)
    closest_position = relative_position + relative_velocity * time_offset[:, None]
    return np.linalg.norm(closest_position, axis=1)


#Save a completed encounter, or sample it during training.
def save_candidate(pair, best, priority, reservoir, rng, low_limit, testing, serial):
    satellite_index, debris_index = pair
    distance, time_index, estimated_distance = best
    candidate = (satellite_index, debris_index, distance, time_index)
    if testing or estimated_distance <= 40 or distance <= 10:
        priority.append(candidate)
    else:
        serial += 1
        keep_sample(reservoir, candidate, serial, rng, low_limit)
    return serial


#Screen nearby objects and group consecutive hits.
def screen(sats, debris, times, rng, low_limit, testing=False):
    satellite_records = create_satrec_array(sats)
    debris_records = create_satrec_array(debris)
    active = {}
    priority = []
    reservoir = []
    hits = failed = successful = encounters = serial = 0

    for time_index, timestamp in enumerate(times):
        sat_errors, sat_positions, sat_velocities = propagate_at_time(satellite_records, timestamp)
        deb_errors, deb_positions, deb_velocities = propagate_at_time(debris_records, timestamp)
        valid_sat_indices = np.flatnonzero(valid_predictions(sat_errors, sat_positions, sat_velocities))
        valid_deb_indices = np.flatnonzero(valid_predictions(deb_errors, deb_positions, deb_velocities))
        successful += len(valid_sat_indices) + len(valid_deb_indices)
        failed += len(sats) + len(debris) - len(valid_sat_indices) - len(valid_deb_indices)
        current = {}
        if len(valid_sat_indices) and len(valid_deb_indices):
            
            nearby_pairs = cKDTree(sat_positions[valid_sat_indices]).sparse_distance_matrix(cKDTree(deb_positions[valid_deb_indices]), SCREENING_DISTANCE, output_type='ndarray')
            hits += len(nearby_pairs)
            sat_indices, deb_indices = (valid_sat_indices[nearby_pairs['i']], valid_deb_indices[nearby_pairs['j']])
            
            relative_position, relative_velocity = (sat_positions[sat_indices] - deb_positions[deb_indices], sat_velocities[sat_indices] - deb_velocities[deb_indices])
            estimate = estimate_distance(relative_position, relative_velocity)
            for i, j, distance, estimated_distance in zip(sat_indices, deb_indices, nearby_pairs['v'], estimate):
                pair = (int(i), int(j))
                previous_best = active.pop(pair, None)
                if previous_best is None:
                    current[pair] = (float(distance), time_index, float(estimated_distance))
                elif estimated_distance < previous_best[2]:
                    current[pair] = (float(distance), time_index, float(estimated_distance))
                else:
                    current[pair] = previous_best
        for pair, best in active.items():
            encounters += 1
            serial = save_candidate(pair, best, priority, reservoir, rng, low_limit, testing, serial)
        active = current
        if (time_index + 1) % 120 == 0 or time_index + 1 == len(times):
            print(f'Screening {time_index + 1}/{len(times)} | priority {len(priority):,} | sampled {len(reservoir):,}', flush=True)
    for pair, best in active.items():
        encounters += 1
        serial = save_candidate(pair, best, priority, reservoir, rng, low_limit, testing, serial)
    return (priority + [x[2] for x in reservoir], dict(screening_hits=hits, detected_encounters=encounters, successful_propagations=successful, failed_propagations=failed, priority_candidates=len(priority), sampled_other_candidates=len(reservoir)))

#Assign the risk level using the refined distance in km.
def get_risk_level(distance):
    if distance <= 1:
        return 'High'
    elif distance <= 10:
        return 'Medium'
    return 'Low'


#Create individual SGP4 records for refinement.
def create_records(objects):
    records = []
    for line1, line2 in zip(objects.tle_line1, objects.tle_line2):
        records.append(Satrec.twoline2rv(line1, line2))
    return records


# Refine the closest approach.
def refine(candidate, sr, dr, sf, df, start, jd, fr, hours=PREDICTION_HOURS):
    sat_index, deb_index, coarse, time_index = candidate
    center = time_index * TIME_STEP_SECONDS
    end = hours * 3600
    lower_bound, upper_bound = (max(0, center - TIME_STEP_SECONDS), min(end, center + TIME_STEP_SECONDS))

    # The optimizer calls these functions for the selected pair.
    def state(t):
        sat_error, sat_position, sat_velocity = sr[sat_index].sgp4(jd, fr + t / 86400)
        deb_error, deb_position, deb_velocity = dr[deb_index].sgp4(jd, fr + t / 86400)
        if sat_error or deb_error:
            return (np.inf, np.nan)
        return (float(np.linalg.norm(np.subtract(sat_position, deb_position))), float(np.linalg.norm(np.subtract(sat_velocity, deb_velocity))))

    def objective(t):
        d, _ = state(t)
        return d if np.isfinite(d) else np.inf
    
    optimization = minimize_scalar(objective, bounds=(lower_bound, upper_bound), method='bounded', options={'xatol': 0.01})
    offsets = [lower_bound, center, upper_bound]
    if optimization.success:
        offsets.append(float(optimization.x))
    t = min(offsets, key=objective)
    d, v = state(t)
    if not np.isfinite(d) or not np.isfinite(v):
        return None
    
    boundary = t <= 0.01 or t >= end - 0.01
    ref_boundary = min(abs(t - lower_bound), abs(t - upper_bound)) <= 0.01
    satellite, debris = (sf[sat_index], df[deb_index])
    return dict(
        satellite_id=satellite['norad_id'],
        debris_id=debris['norad_id'],
        prediction_start=start.isoformat(),
        coarse_distance_km=coarse,
        coarse_tca=(start + timedelta(seconds=center)).isoformat(),
        min_separation_km=d,
        tca=(start + timedelta(seconds=t)).isoformat(),
        time_to_tca_minutes=t / 60,
        relative_speed_km_s=v,
        distance_improvement_km=coarse - d,
        boundary_minimum=boundary,
        refinement_window_boundary=ref_boundary,
        optimization_success=bool(optimization.success),
        satellite_inclination_deg=satellite['inclination_deg'],
        debris_inclination_deg=debris['inclination_deg'],
        inclination_difference_deg=abs(satellite['inclination_deg'] - debris['inclination_deg']),
        satellite_eccentricity=satellite['eccentricity'],
        debris_eccentricity=debris['eccentricity'],
        satellite_mean_motion=satellite['mean_motion_rev_day'],
        debris_mean_motion=debris['mean_motion_rev_day'],
        satellite_epoch=satellite['epoch'].isoformat(),
        debris_epoch=debris['epoch'].isoformat(),
        requires_review=bool(boundary or ref_boundary or (not optimization.success)),
        risk_level=get_risk_level(d),
    )

#Process historical prediction windows.
def run(mode, max_windows, low_limit):
    testing = mode == 'testing'
    folder = ROOT / 'outputs' / mode / ('conjunctions_unbalanced' if testing else 'conjunctions_targeted')
    folder.mkdir(parents=True, exist_ok=True)
    done = 0
    for month in DATASET_MONTHS[mode]:
        sats, debris = load_monthly_data(mode, month)
        for start in generate_prediction_windows(sats, debris, month):
            date = start.strftime('%Y-%m-%d')
            output_path = folder / f'conjunctions_{date}.csv'
            checkpoint_path = folder / f'summary_{date}.json'
            if checkpoint_path.exists() and output_path.exists():
                if json.loads(checkpoint_path.read_text())['low_limit'] != low_limit:
                    raise ValueError('Checkpoint uses a different low limit.')
                print('Already completed:', date)
                continue
            if max_windows is not None and done >= max_windows:
                return
            selected_satellites, selected_debris = prepare_window(sats, debris, start, satellite_count=1500 if testing else None, debris_count=3000 if testing else None)
            if selected_satellites.empty or selected_debris.empty:
                continue
            rng = np.random.default_rng(int(start.strftime('%Y%m%d')))
            start_clock = time.perf_counter()
            print('\nWINDOW:', date, 'Satellites:', len(selected_satellites), 'Debris:', len(selected_debris), flush=True)
            candidates, stats = screen(selected_satellites, selected_debris, generate_timestamps(start), rng, low_limit, testing=testing)
            satellite_records = create_records(selected_satellites)
            debris_records = create_records(selected_debris)
            satellite_rows, debris_rows = (selected_satellites.to_dict('records'), selected_debris.to_dict('records'))
            jd, fr = jday(start.year, start.month, start.day, start.hour, start.minute, start.second)
            counts = dict(Low=0, Medium=0, High=0)
            saved = dict(counts)
            review = failed = 0
            low = []
            with output_path.with_suffix('.tmp').open('w', newline='', encoding='utf-8') as output_file:
                writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
                writer.writeheader()
                for candidate_number, candidate in enumerate(candidates, 1):
                    row = refine(candidate, satellite_records, debris_records, satellite_rows, debris_rows, start, jd, fr)
                    if row is None:
                        failed += 1
                    elif row['requires_review']:
                        review += 1
                    else:
                        risk = row['risk_level']
                        counts[risk] += 1
                        if testing or risk != 'Low':
                            writer.writerow(row)
                            saved[risk] += 1
                        else:
                            keep_sample(low, row, candidate_number, rng, low_limit)
                    if candidate_number % 50000 == 0 or candidate_number == len(candidates):
                        print(f'Refinement {candidate_number:,}/{len(candidates):,} | {counts}', flush=True)
                for _, _, row in low:
                    writer.writerow(row)
                if not testing:
                    saved['Low'] = len(low)
            output_path.with_suffix('.tmp').replace(output_path)
            summary = dict(
                date=date,
                low_limit=low_limit,
                mode=mode,
                satellite_count=len(selected_satellites),
                debris_count=len(selected_debris),
                **stats,
                refined_usable_counts=counts,
                usable_counts=saved,
                review_cases=review,
                failed_refinements=failed,
                elapsed_minutes=(time.perf_counter() - start_clock) / 60,
                result_file=output_path.name,
            )
            checkpoint_path.with_suffix('.tmp').write_text(json.dumps(summary, indent=2))
            checkpoint_path.with_suffix('.tmp').replace(checkpoint_path)
            totals = dict(Low=0, Medium=0, High=0)
            for summary_path in folder.glob('summary_*.json'):
                saved_summary = json.loads(summary_path.read_text())
                if (folder / saved_summary['result_file']).exists():
                    for key in totals:
                        totals[key] += saved_summary['usable_counts'][key]
            print('WINDOW COMPLETED:', date, 'Saved:', saved, 'Cumulative (before deduplication):', totals, flush=True)
            done += 1

#Process live prediction data.
def run_inference():
    output_dir = ROOT / 'outputs' / 'inference'
    settings = json.loads((output_dir / 'prediction_settings.json').read_text())
    start = pd.Timestamp(settings['prediction_start']).to_pydatetime()
    objects = pd.read_csv(output_dir / 'selected_objects.csv')
    objects['epoch'] = pd.to_datetime(objects.epoch, format='ISO8601', utc=True)
    selected_satellites = objects[objects.object_type.eq('PAYLOAD')]
    selected_debris = objects[objects.object_type.eq('DEBRIS')]
    candidates, stats = screen(selected_satellites, selected_debris, generate_timestamps(start, settings['hours']), np.random.default_rng(42), LOW_LIMIT, testing=True)
    satellite_records = create_records(selected_satellites)
    debris_records = create_records(selected_debris)
    satellite_rows, debris_rows = (selected_satellites.to_dict('records'), selected_debris.to_dict('records'))
    jd, fr = jday(start.year, start.month, start.day, start.hour, start.minute, start.second)
    counts = dict(Low=0, Medium=0, High=0)
    failed = review = 0
    output_path = output_dir / 'expanded_conjunctions.csv'
    temporary_path = output_path.with_suffix('.tmp')
    with temporary_path.open('w', newline='', encoding='utf-8') as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
        writer.writeheader()
        for candidate_number, candidate in enumerate(candidates, 1):
            row = refine(candidate, satellite_records, debris_records, satellite_rows, debris_rows, start, jd, fr, settings['hours'])
            if row is None:
                failed += 1
            else:
                writer.writerow(row)
                counts[row['risk_level']] += 1
                review += int(row['requires_review'])
            if candidate_number % 50000 == 0:
                print('Refined', candidate_number, flush=True)
    temporary_path.replace(output_path)
    summary = dict(**stats, counts=counts, review_cases=review, failed_refinements=failed)
    (output_dir / 'detection_summary.json').write_text(json.dumps(summary, indent=2))
    print(summary)

#Run program.
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['training', 'testing', 'inference'], default='training')
    p.add_argument('--max-windows', type=int)
    p.add_argument('--low-limit', type=int, default=LOW_LIMIT)
    a = p.parse_args()
    if a.low_limit <= 0 or (a.max_windows is not None and a.max_windows <= 0):
        p.error('Limits must be positive')
    if a.mode == 'inference':
        run_inference()
    else:
        run(a.mode, a.max_windows, a.low_limit)
