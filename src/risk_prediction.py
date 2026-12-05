# 
# Responsible students:
# - Lareen Sumily – 2317316
#
# Description:
# This code uses the trained XGBoost model to predict
# risk levels for validated conjunctions.
#
# Main tasks:
# 1. Load the saved model and orbital records.
# 2. Recover the physics-based features.
# 3. Predict risk levels and class scores.
# 4. Compare predictions with reference labels.
# 5. Save testing and live prediction results.
#
# Input: Validated conjunctions and trained model.
# Output: Risk predictions and testing summary.
# 

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sgp4.api import Satrec, jday
from xgboost import XGBClassifier
from orbital_propagation import load_monthly_data, prepare_window, TIME_STEP_SECONDS
from risk_classification import FEATURES as BASE_FEATURES, LEVELS, TEST_DATES, counts

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / 'models' / 'physics_v2'
NEW_FEATURES = [
    'linear_miss_distance_km',
    'linear_offset_seconds',
    'coarse_relative_speed_km_s',
    'closing_speed_km_s',
    'relative_x_km',
    'relative_y_km',
    'relative_z_km',
    'relative_vx_km_s',
    'relative_vy_km_s',
    'relative_vz_km_s',
    'satellite_tle_age_hours',
    'debris_tle_age_hours',
    'mean_motion_difference',
]
FEATURES = BASE_FEATURES + NEW_FEATURES

#Build a lookup table using NORAD IDs.
def lookup(frame):
    records = {}
    for row in frame.itertuples(index=False):
        object_id = str(int(row.norad_id))
        record = Satrec.twoline2rv(row.tle_line1, row.tle_line2)
        records[object_id] = (row.epoch, record)
    return records


#Recover the physics features at the coarse closest approach.
def calculate_features(row, satellite_lookup, debris_lookup, start):
    satellite_epoch, satellite_record = satellite_lookup[str(int(row.satellite_id))]
    debris_epoch, debris_record = debris_lookup[str(int(row.debris_id))]
    if satellite_epoch != row.satellite_epoch or debris_epoch != row.debris_epoch or row.prediction_start != start:
        raise ValueError('TLE epoch or prediction start mismatch')

    timestamp = row.coarse_tca
    jd, fr = jday(timestamp.year, timestamp.month, timestamp.day,
                  timestamp.hour, timestamp.minute,
                  timestamp.second + timestamp.microsecond / 1e6)
    sat_error, sat_position, sat_velocity = satellite_record.sgp4(jd, fr)
    deb_error, deb_position, deb_velocity = debris_record.sgp4(jd, fr)
    if sat_error or deb_error:
        raise ValueError('SGP4 recovery failed')

    relative_position = np.subtract(sat_position, deb_position)
    relative_velocity = np.subtract(sat_velocity, deb_velocity)
    distance = np.linalg.norm(relative_position)
    speed = np.linalg.norm(relative_velocity)
    if not np.isfinite(np.r_[relative_position, relative_velocity]).all() or abs(distance - row.coarse_distance_km) > 0.001:
        raise ValueError(f'Coarse distance mismatch: {distance} vs {row.coarse_distance_km}')

    #Estimate the closest distance using constant relative velocity.
    dot_product = float(relative_position @ relative_velocity)
    speed_squared = float(relative_velocity @ relative_velocity)
    offset = -dot_product / max(speed_squared, 1e-20)
    half_step = TIME_STEP_SECONDS / 2
    time_offset = float(np.clip(offset, -half_step, half_step))
    miss_distance = np.linalg.norm(relative_position + relative_velocity * time_offset)
    closing_speed = -dot_product / max(distance, 1e-20)
    satellite_age = (start - satellite_epoch).total_seconds() / 3600
    debris_age = (start - debris_epoch).total_seconds() / 3600
    motion_difference = abs(row.satellite_mean_motion - row.debris_mean_motion)

    return [miss_distance, time_offset, speed, closing_speed,
            *relative_position, *relative_velocity,
            satellite_age, debris_age, motion_difference]


def recover(df, sm, bm, start):
    for column in ['prediction_start', 'coarse_tca', 'satellite_epoch', 'debris_epoch']:
        df[column] = pd.to_datetime(df[column], format='ISO8601', utc=True)
    values = np.empty((len(df), len(NEW_FEATURES)))
    for index, row in enumerate(df.itertuples(index=False)):
        values[index] = calculate_features(row, sm, bm, start)
    df[NEW_FEATURES] = values
    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError('Invalid features')
    return df


#Load the saved model and check the feature order.
def load_model():
    config = json.loads((MODEL_DIR / 'model_config.json').read_text())
    if config['features'] != FEATURES:
        raise ValueError('V2 feature mismatch')
    model = XGBClassifier()
    model.load_model(MODEL_DIR / 'xgboost_risk_model.json')
    return model


#Add model predictions and class scores to a batch.
def predict_batch(df, model, allow_empty=False):
    X = df[FEATURES].astype('float32')
    if allow_empty and len(df) == 0:
        predictions = np.empty(0, dtype=int)
        scores = np.empty((0, 3))
    else:
        predictions = model.predict(X).astype(int)
        scores = model.predict_proba(X)
    df['ai_risk_label'] = predictions
    df['ai_risk_level'] = pd.Series(predictions, index=df.index).map(dict(enumerate(LEVELS)))
    for index, level in enumerate(LEVELS):
        df[level.lower() + '_class_score'] = scores[:, index]
    df['ai_rule_agreement'] = df.risk_label == predictions
    return predictions


#Predict historical testing data in batches.
def run(batch_size):
    output_dir = ROOT / 'outputs' / 'testing'
    prediction_dir = output_dir / 'predictions'
    prediction_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'prediction_summary.json').unlink(missing_ok=True)
    summary = json.loads((output_dir / 'classification_summary.json').read_text())
    if summary['dates'] != TEST_DATES or summary['balanced']:
        raise ValueError('Invalid testing summary')
    model = load_model()
    confusion_matrix = np.zeros((3, 3), dtype=np.int64)
    loaded_month = None
    for date in TEST_DATES:
        start = pd.Timestamp(date, tz='UTC')
        if loaded_month != start.month:
            loaded_month = start.month
            satellites, debris = load_monthly_data('testing', loaded_month)
        selected_satellites, selected_debris = prepare_window(satellites, debris, start, satellite_count=1500, debris_count=3000)
        satellite_lookup, debris_lookup = (lookup(selected_satellites), lookup(selected_debris))
        output_path = prediction_dir / f'risk_predictions_{date}.csv'
        temporary_path = output_path.with_suffix('.tmp')
        daily_matrix = np.zeros((3, 3), dtype=np.int64)
        first_batch = True
        for batch in pd.read_csv(output_dir / 'validated' / f'validated_{date}.csv', chunksize=batch_size, dtype={'satellite_id': 'string', 'debris_id': 'string', 'pair_id': 'string'}):
            batch = recover(batch, satellite_lookup, debris_lookup, start)
            predictions = predict_batch(batch, model)
            reference_labels = batch.risk_label.to_numpy(dtype=int)
            np.add.at(daily_matrix, (reference_labels, predictions), 1)
            batch.to_csv(temporary_path, mode='w' if first_batch else 'a', header=first_batch, index=False)
            first_batch = False
            print(date, 'predicted', int(daily_matrix.sum()), flush=True)
        temporary_path.replace(output_path)
        confusion_matrix += daily_matrix
        print('WINDOW COMPLETED:', date, daily_matrix.tolist(), flush=True)
    expected = [summary['validated'][k] for k in LEVELS]
    if confusion_matrix.sum(axis=1).tolist() != expected:
        raise ValueError('Prediction counts mismatch')
    result = dict(records=int(confusion_matrix.sum()), reference_counts=dict(zip(LEVELS, expected)), predicted_counts=dict(zip(LEVELS, confusion_matrix.sum(axis=0).tolist())), confusion_matrix=confusion_matrix.tolist(), class_order=LEVELS, model='physics_v2', score_note='Class scores are not collision probabilities')
    (output_dir / 'prediction_summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print('Saved to:', prediction_dir)

#Predict live conjunctions using the saved model.
def run_inference(batch_size):
    output_dir = ROOT / 'outputs' / 'inference'
    settings = json.loads((output_dir / 'prediction_settings.json').read_text())
    start = pd.Timestamp(settings['prediction_start'])
    objects = pd.read_csv(output_dir / 'selected_objects.csv')
    objects['epoch'] = pd.to_datetime(objects.epoch, format='ISO8601', utc=True)
    satellite_lookup = lookup(objects[objects.object_type.eq('PAYLOAD')])
    debris_lookup = lookup(objects[objects.object_type.eq('DEBRIS')])
    model = load_model()
    output_path = output_dir / 'risk_predictions.csv'
    temporary_path = output_path.with_suffix('.tmp')
    first_batch = True
    total = 0
    for batch in pd.read_csv(output_dir / 'validated_conjunctions.csv', chunksize=batch_size, dtype={'satellite_id': 'string', 'debris_id': 'string'}):
        batch = recover(batch, satellite_lookup, debris_lookup, start)
        predictions = predict_batch(batch, model, allow_empty=True)
        #Keep the higher of the reference and AI risk levels.
        batch['final_risk_label'] = np.maximum(batch.risk_label.to_numpy(dtype=int), predictions)
        batch['final_risk_level'] = batch.final_risk_label.map(dict(enumerate(LEVELS)))
        batch['requires_review'] = ~batch.ai_rule_agreement
        batch.to_csv(temporary_path, mode='w' if first_batch else 'a', header=first_batch, index=False)
        first_batch = False
        total += len(batch)
        print('Predicted', total, flush=True)
    temporary_path.replace(output_path)
    print('Saved to:', output_path)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['testing', 'inference'], default='testing')
    parser.add_argument('--batch-size', type=int, default=50000)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    if args.mode == 'inference':
        run_inference(args.batch_size)
    else:
        run(args.batch_size)
