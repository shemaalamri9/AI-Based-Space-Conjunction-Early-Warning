# 
# Responsible students:
# - Lareen Sumily – 2317316
#
# Description:
# This code prepares the detected conjunctions
# before using them in the machine learning model.
# It checks the data, removes duplicate events,
# assigns risk labels, and balances the training data.
#
# Main tasks:
# 1. Load the detected conjunctions.
# 2. Validate the conjunction records.
# 3. Assign numerical risk labels.
# 4. Remove duplicate conjunction events.
# 5. Balance the training dataset.
# 6. Prepare testing and live prediction data.
# 7. Save the processed datasets and summaries.
#
# Input: Detected conjunction CSV files.
# Output: Validated data, rejected records,
#         duplicate records, and training dataset.
#

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / 'outputs' / 'training'
SOURCE = OUTPUT_DIR / 'conjunctions_targeted'

HIGH_RISK_DISTANCE = 1
MEDIUM_RISK_DISTANCE = 10
FEATURES = ['coarse_distance_km', 'coarse_time_to_tca_minutes', 'satellite_inclination_deg', 'debris_inclination_deg', 'inclination_difference_deg', 'satellite_eccentricity', 'debris_eccentricity', 'satellite_mean_motion', 'debris_mean_motion']
LEVELS = ['Low', 'Medium', 'High']
DATES = [f'2026-{m:02d}-{d:02d}' for m, days in [(1, range(23, 31)), (2, range(25, 28)), (6, range(22, 30)), (7, range(22, 31))] for d in days]

#Count records in each risk class.
def counts(df):
    distribution = df.risk_level.value_counts()
    result = {}
    for level in LEVELS:
        result[level] = int(distribution.get(level, 0))
    return result

#Load training files and check their summaries.
def load_conjunctions():
    frames = []
    for date in DATES:
        path = SOURCE / f'conjunctions_{date}.csv'
        check = json.loads((SOURCE / f'summary_{date}.json').read_text())
        df = pd.read_csv(path, dtype={'satellite_id': 'string', 'debris_id': 'string'})
        if counts(df) != check['usable_counts'] or len(df) != sum(check['usable_counts'].values()):
            raise ValueError(f'Checkpoint mismatch: {date}')
        if not pd.to_datetime(df.prediction_start, utc=True, format='ISO8601').dt.strftime('%Y-%m-%d').eq(date).all():
            raise ValueError(f'Unexpected prediction date: {date}')
        frames.append(df)
        print(date, counts(df), flush=True)
    return pd.concat(frames, ignore_index=True)

#Check nonnegative distances and refinement results.
def check_distances(df, valid):
    valid &= df.min_separation_km.ge(0) & df.coarse_distance_km.ge(0) & df.relative_speed_km_s.ge(0)
    valid &= df.min_separation_km.le(df.coarse_distance_km + 1e-06)
    return valid

#Check the prediction window and TCA consistency.
def check_times(df, valid):
    valid &= df.coarse_time_to_tca_minutes.between(0, 1440) & df.time_to_tca_minutes.between(0, 1440)
    valid &= ((df.tca - df.prediction_start).dt.total_seconds() / 60 - df.time_to_tca_minutes).abs().le(1e-05)
    return valid

#Check orbital values and TLE age.
def check_orbits(df, valid):
    for object_type in ['satellite', 'debris']:
        valid &= df[f'{object_type}_inclination_deg'].between(0, 180)
        valid &= df[f'{object_type}_eccentricity'].between(0, 1, inclusive='left')
        valid &= df[f'{object_type}_mean_motion'].gt(0)
        valid &= (df.prediction_start - df[f'{object_type}_epoch']).between(pd.Timedelta(0), pd.Timedelta(days=3))
    valid &= (df.inclination_difference_deg - (df.satellite_inclination_deg - df.debris_inclination_deg).abs()).abs().le(1e-06)
    return valid

#Reject uncertain or unsuccessful refinements.
def check_review_flags(df, valid):
    for column, expected in [('requires_review', 'false'), ('boundary_minimum', 'false'), ('refinement_window_boundary', 'false'), ('optimization_success', 'true')]:
        valid &= df[column].astype(str).str.lower().eq(expected)
    return valid

#Convert data types, apply checks and assign risk labels.
def validate_data(df):
    df = df.copy()
    for column in ['prediction_start', 'coarse_tca', 'tca', 'satellite_epoch', 'debris_epoch']:
        df[column] = pd.to_datetime(df[column], utc=True, format='ISO8601', errors='coerce')
    df['coarse_time_to_tca_minutes'] = (df.coarse_tca - df.prediction_start).dt.total_seconds() / 60
    numeric_columns = FEATURES + ['min_separation_km', 'time_to_tca_minutes', 'relative_speed_km_s']
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors='coerce')
    valid = pd.Series(np.isfinite(df[numeric_columns].to_numpy()).all(axis=1), index=df.index)
    for column in ['satellite_id', 'debris_id', 'prediction_start', 'coarse_tca', 'tca', 'satellite_epoch', 'debris_epoch']:
        valid &= df[column].notna()
    valid &= df.satellite_id.ne(df.debris_id).fillna(False)
    
    valid = check_distances(df, valid)
    valid = check_times(df, valid)
    valid = check_orbits(df, valid)
    valid = check_review_flags(df, valid)
    
    labels = np.select([df.min_separation_km.le(HIGH_RISK_DISTANCE), df.min_separation_km.le(MEDIUM_RISK_DISTANCE)], [2, 1], default=0)
    df['risk_label'] = labels
    valid &= df.risk_level.eq(df.risk_label.map(dict(enumerate(LEVELS))))
    rejected = df.loc[~valid].copy()
    return (df.loc[valid].copy(), rejected)

#Group nearby events and keep the earliest prediction.
def deduplicate(df, seconds):
    df = df.sort_values(['satellite_id', 'debris_id', 'tca', 'prediction_start'], kind='stable').copy()
    pair_columns = ['satellite_id', 'debris_id']
    time_gap = df.groupby(pair_columns, sort=False).tca.diff().dt.total_seconds()
    
    df['_event'] = (time_gap.isna() | time_gap.gt(seconds)).cumsum()
    df = df.sort_values(['prediction_start', 'tca'], kind='stable')
    duplicate = df.duplicated('_event')
    removed = df.loc[duplicate].drop(columns='_event')
    kept = df.loc[~duplicate].drop(columns='_event').copy()
    kept['pair_id'] = kept.satellite_id + '_' + kept.debris_id
    return (kept, removed)

#Sample each class equally and shuffle the result.
def balance_dataset(clean, records_per_class):
    groups = []
    for level in LEVELS:
        class_data = clean[clean.risk_level.eq(level)]
        selected = class_data.sample(n=records_per_class, random_state=42)
        groups.append(selected)
    balanced = pd.concat(groups)
    return balanced.sample(frac=1, random_state=42)

#Prepare the balanced training dataset.
def risk_classification(target=10000, duplicate_seconds=60):
    raw = load_conjunctions()
    print('\nOriginal:', len(raw), counts(raw))
    valid, rejected = validate_data(raw)
    del raw
    clean, duplicates = deduplicate(valid, duplicate_seconds)
    del valid
    print('Rejected:', len(rejected), counts(rejected))
    print('Duplicates:', len(duplicates), counts(duplicates))
    available = counts(clean)
    print('Validated:', len(clean), available)
    n = min(target, *available.values())
    if n == 0:
        raise ValueError('At least one class is empty; cannot balance.')
    balanced = balance_dataset(clean, n)
    clean.to_csv(OUTPUT_DIR / 'validated_conjunctions.csv', index=False)
    rejected.to_csv(OUTPUT_DIR / 'rejected_conjunctions.csv', index=False)
    duplicates.to_csv(OUTPUT_DIR / 'duplicate_conjunctions.csv', index=False)
    balanced.to_csv(OUTPUT_DIR / 'training_dataset.csv', index=False)
    (OUTPUT_DIR / 'feature_columns.json').write_text(json.dumps(FEATURES, indent=2))
    summary = dict(validated=available, rejected=counts(rejected), duplicates=counts(duplicates), balanced=counts(balanced), target_per_class=target, actual_per_class=n, duplicate_seconds=duplicate_seconds, features=FEATURES)
    (OUTPUT_DIR / 'classification_summary.json').write_text(json.dumps(summary, indent=2))
    print('\nBALANCED TRAINING DATASET:', len(balanced), counts(balanced))
    print('Unique pairs:', balanced.pair_id.nunique())
    print('Saved to:', OUTPUT_DIR)
TEST_DATES = [f'2026-{m:02d}-{d:02d}' for m, days in [(8, range(28, 31)), (9, range(23, 30)), (10, range(25, 31))] for d in days]


def deduplicate_daily(valid, seconds, date, previous_events):
    pair_columns = ['satellite_id', 'debris_id']
    valid = valid.sort_values(pair_columns + ['tca', 'prediction_start'], kind='stable')
    time_gap = valid.groupby(pair_columns, sort=False).tca.diff().dt.total_seconds()
    valid['_event'] = (time_gap.isna() | time_gap.gt(seconds)).cumsum()
    # Only the first event of each pair can overlap the previous day.
    first = valid.drop_duplicates('_event')
    cross_day_events = set()
    for satellite_id, debris_id, tca, event in first.drop_duplicates(pair_columns)[pair_columns + ['tca', '_event']].itertuples(index=False, name=None):
        previous_tca = previous_events.get((satellite_id, debris_id))
        if previous_tca is not None and 0 <= (tca - previous_tca).total_seconds() <= seconds:
            cross_day_events.add(event)
    last = valid.drop_duplicates(pair_columns, keep='last')
    
    cutoff = pd.Timestamp(date, tz='UTC') + pd.Timedelta(days=1) - pd.Timedelta(seconds=seconds)
    previous_events = {}
    for record in last.loc[last.tca.ge(cutoff)].itertuples():
        previous_events[record.satellite_id, record.debris_id] = record.tca
    valid = valid.sort_values(['prediction_start', 'tca'], kind='stable')
    duplicate_mask = valid.duplicated('_event') | valid['_event'].isin(cross_day_events)
    duplicates = valid.loc[duplicate_mask].drop(columns='_event')
    clean = valid.loc[~duplicate_mask].drop(columns='_event').copy()
    clean['pair_id'] = clean.satellite_id + '_' + clean.debris_id
    return (clean, duplicates, previous_events)

#Process testing data without balancing.
def testing_classification(seconds=60):
    output_dir = ROOT / 'outputs' / 'testing'
    source = output_dir / 'conjunctions_unbalanced'
    validated_dir = output_dir / 'validated'
    validated_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'classification_summary.json').unlink(missing_ok=True)
    totals = {k: dict.fromkeys(LEVELS, 0) for k in ['original', 'rejected', 'duplicates', 'validated']}
    previous_events = {}
    for date in TEST_DATES:
        check = json.loads((source / f'summary_{date}.json').read_text())
        raw = pd.read_csv(source / f'conjunctions_{date}.csv', dtype={'satellite_id': 'string', 'debris_id': 'string'})
        if counts(raw) != check['usable_counts'] or check.get('mode') != 'testing':
            raise ValueError(f'Checkpoint mismatch {date}')
        if not pd.to_datetime(raw.prediction_start, format='ISO8601', utc=True).dt.strftime('%Y-%m-%d').eq(date).all():
            raise ValueError(f'Date mismatch {date}')
        original = counts(raw)
        valid, rejected = validate_data(raw)
        del raw
        clean, duplicates, previous_events = deduplicate_daily(valid, seconds, date, previous_events)
        for name, frame in [('validated', clean), ('rejected', rejected), ('duplicates', duplicates)]:
            path = validated_dir / f'{name}_{date}.csv'
            temporary_path = path.with_suffix('.tmp')
            frame.to_csv(temporary_path, index=False)
            temporary_path.replace(path)
        daily = dict(original=original, rejected=counts(rejected), duplicates=counts(duplicates), validated=counts(clean))
        for name, distribution in daily.items():
            for level, n in distribution.items():
                totals[name][level] += n
        print(date, daily, flush=True)
    for level in LEVELS:
        assert totals['original'][level] == sum((totals[k][level] for k in ['rejected', 'duplicates', 'validated']))
    (output_dir / 'classification_summary.json').write_text(json.dumps(dict(**totals, dates=TEST_DATES, duplicate_seconds=seconds, balanced=False), indent=2))
    print('TESTING SUMMARY:', json.dumps(totals, indent=2))
    print('Saved to:', validated_dir)

#Prepare live data and retain rejected cases for review.
def inference_classification(seconds=60):
    output_dir = ROOT / 'outputs' / 'inference'
    raw = pd.read_csv(output_dir / 'expanded_conjunctions.csv', dtype={'satellite_id': 'string', 'debris_id': 'string'})
    valid, rejected = validate_data(raw)
    clean, duplicates = deduplicate(valid, seconds)
    for name, frame in [('validated_conjunctions', clean), ('rejected_conjunctions', rejected), ('duplicate_conjunctions', duplicates)]:
        frame.to_csv(output_dir / f'{name}.csv', index=False)
    summary = dict(original=counts(raw), validated=counts(clean), rejected=counts(rejected), duplicates=counts(duplicates))
    (output_dir / 'classification_summary.json').write_text(json.dumps(summary, indent=2))
    print(summary)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['training', 'testing', 'inference'], default='training')
    parser.add_argument('--target-per-class', type=int, default=10000)
    parser.add_argument('--duplicate-seconds', type=int, default=60)
    args = parser.parse_args()
    if args.target_per_class < 1 or args.duplicate_seconds < 0:
        parser.error('Invalid target or duplicate tolerance')
    if args.mode == 'testing':
        testing_classification(args.duplicate_seconds)
    elif args.mode == 'inference':
        inference_classification(args.duplicate_seconds)
    else:
        risk_classification(args.target_per_class, args.duplicate_seconds)
