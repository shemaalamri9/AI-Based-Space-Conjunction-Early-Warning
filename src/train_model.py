# 
# Responsible students:
# - Shimaa Alamri – 2312502
# 
# Description:
# This code calculates physics-based features and
# trains the XGBoost model to classify conjunction risk.
#
# Main tasks:
# 1. Recover orbital positions and velocities.
# 2. Calculate additional physics features.
# 3. Split training and validation data by date.
# 4. Train and compare the model with baselines.
# 5. Train the final model and save the results.
#
# Input: Balanced training data and cleaned TLE data.
# Output: Enhanced dataset, model and validation results.
# 

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sgp4.api import Satrec, jday
from orbital_propagation import load_monthly_data, prepare_window, TIME_STEP_SECONDS
from risk_classification import FEATURES as BASE_FEATURES, HIGH_RISK_DISTANCE, MEDIUM_RISK_DISTANCE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT/'outputs'/'training'
OUT = SOURCE/'physics_v2'
MODELS = ROOT/'models'/'physics_v2'
NEW_FEATURES = ['linear_miss_distance_km','linear_offset_seconds','coarse_relative_speed_km_s','closing_speed_km_s','relative_x_km','relative_y_km','relative_z_km','relative_vx_km_s','relative_vy_km_s','relative_vz_km_s','satellite_tle_age_hours','debris_tle_age_hours','mean_motion_difference']
FEATURES = BASE_FEATURES + NEW_FEATURES

#Create a lookup table for the selected TLE records.
def create_lookup(objects):
    records = {}
    for row in objects.itertuples(index=False):
        object_id = str(int(row.norad_id))
        record = Satrec.twoline2rv(row.tle_line1, row.tle_line2)
        records[object_id] = (row.epoch, record)
    return records


#Calculate the additional features at the coarse approach time.
def calculate_features(row, start, satellite_lookup, debris_lookup):
    sat_epoch, satellite = satellite_lookup[str(int(row.satellite_id))]
    deb_epoch, debris = debris_lookup[str(int(row.debris_id))]
    if sat_epoch != row.satellite_epoch or deb_epoch != row.debris_epoch:
        raise ValueError(f'TLE epoch mismatch at row {row.Index}')

    timestamp = row.coarse_tca
    seconds = timestamp.second + timestamp.microsecond / 1e6
    jd, fr = jday(timestamp.year, timestamp.month, timestamp.day,
                  timestamp.hour, timestamp.minute, seconds)
    sat_error, sat_position, sat_velocity = satellite.sgp4(jd, fr)
    deb_error, deb_position, deb_velocity = debris.sgp4(jd, fr)
    if sat_error or deb_error:
        raise ValueError(f'SGP4 failure at row {row.Index}')

    relative_position = np.subtract(sat_position, deb_position)
    relative_velocity = np.subtract(sat_velocity, deb_velocity)
    distance = np.linalg.norm(relative_position)
    speed = np.linalg.norm(relative_velocity)
    if not np.isfinite(np.r_[relative_position, relative_velocity]).all() or abs(distance - row.coarse_distance_km) > 0.001:
        raise ValueError(f'Coarse distance mismatch at row {row.Index}: {distance} vs {row.coarse_distance_km}')

    #Estimate the closest distance assuming constant relative velocity.
    dot_product = float(relative_position @ relative_velocity)
    speed_squared = float(relative_velocity @ relative_velocity)
    offset = -dot_product / max(speed_squared, 1e-20)
    half_step = TIME_STEP_SECONDS / 2
    time_offset = float(np.clip(offset, -half_step, half_step))
    miss_distance = np.linalg.norm(relative_position + relative_velocity * time_offset)
    closing_speed = -dot_product / max(distance, 1e-20)
    satellite_age = (start - sat_epoch).total_seconds() / 3600
    debris_age = (start - deb_epoch).total_seconds() / 3600
    motion_difference = abs(row.satellite_mean_motion - row.debris_mean_motion)

    #Keep the same order as NEW_FEATURES.
    return [miss_distance, time_offset, speed, closing_speed,
            *relative_position, *relative_velocity,
            satellite_age, debris_age, motion_difference]


#Recover features for each historical prediction window.
def recover():
    df = pd.read_csv(SOURCE / 'training_dataset.csv', dtype={'pair_id': str})
    time_columns = ['prediction_start', 'coarse_tca', 'satellite_epoch', 'debris_epoch']
    for column in time_columns:
        df[column] = pd.to_datetime(df[column], format='ISO8601', utc=True)
    if df[time_columns].isna().any().any():
        raise ValueError('Missing timestamps')

    values = np.full((len(df), len(NEW_FEATURES)), np.nan)
    for month, monthly in df.groupby(df.prediction_start.dt.month):
        satellites, debris = load_monthly_data('training', int(month))
        for start, group in monthly.groupby('prediction_start'):
            selected_satellites, selected_debris = prepare_window(satellites, debris, start)
            satellite_lookup = create_lookup(selected_satellites)
            debris_lookup = create_lookup(selected_debris)
            for row in group.itertuples():
                values[row.Index] = calculate_features(row, start, satellite_lookup, debris_lookup)
            print('Recovered', start.date(), len(group), 'samples', flush=True)
    if not np.isfinite(values).all():
        raise ValueError('Invalid recovered features')
    df[NEW_FEATURES] = values
    df.to_csv(OUT / 'enhanced_training_dataset.csv', index=False)
    return df


LEVELS = ['Low', 'Medium', 'High']
SEED = 42
PARAMS = dict(objective='multi:softprob', num_class=3, n_estimators=200,
              max_depth=4, learning_rate=0.05, reg_alpha=0.1, reg_lambda=1,
              tree_method='hist', eval_metric='mlogloss', importance_type='gain',
              random_state=SEED, n_jobs=-1)

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding='utf-8')

def distribution(df):
    result = {}
    for label, name in enumerate(LEVELS):
        result[name] = int(df.risk_label.eq(label).sum())
    return result

def fit(df):
    if set(df.risk_label) != {0,1,2}:
        raise ValueError('Missing class')
    model = XGBClassifier(**PARAMS)
    X = df[FEATURES].astype("float32")
    y = df.risk_label.astype(int)
    model.fit(X, y)
    return model

def metrics(y,p):
    return dict(accuracy=float(accuracy_score(y,p)), balanced_accuracy=float(balanced_accuracy_score(y,p)),
                macro_f1=float(f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)),
                weighted_f1=float(f1_score(y,p,average='weighted',zero_division=0)),
                records=len(y), confusion_matrix=confusion_matrix(y,p,labels=[0,1,2]).tolist(),
                classification_report=classification_report(y,p,labels=[0,1,2],target_names=LEVELS,output_dict=True,zero_division=0))

#Split by time and remove shared object pairs.
def split_dataset(df):
    val = df[df.prediction_start.dt.month.eq(7)].copy()
    early = df[df.prediction_start.dt.month.isin([1,2,6])].copy()
    overlap = early.pair_id.isin(val.pair_id)
    train = early.loc[~overlap].copy()
    if train.empty or val.empty or set(val.risk_label) != {0,1,2}:
        raise ValueError('Invalid temporal split')
    assert train.prediction_start.max() < val.prediction_start.min()
    assert not set(train.pair_id)&set(val.pair_id)
    print('Full balanced dataset:',len(df),distribution(df))
    print('Development training:',len(train),distribution(train))
    print('July validation:',len(val),distribution(val))
    print('Training rows removed for pair overlap:',int(overlap.sum()))
    print('Remaining overlapping pairs: 0')
    return train, val, overlap


#Compare the development model with three baselines.
def evaluate_model(model, train, val, overlap):
    p = model.predict(val[FEATURES].astype('float32')).astype(int)
    y = val.risk_label.astype(int)
    coarse = np.select([val.coarse_distance_km.le(1),val.coarse_distance_km.le(10)],[2,1],default=0)
    linear = np.select([val.linear_miss_distance_km.le(1),val.linear_miss_distance_km.le(10)],[2,1],default=0)
    majority = np.full(len(val),int(train.risk_label.value_counts().idxmax()))
    result = dict(evaluation_type='Temporal validation on sampled July data, not independent testing',
                  training_records=len(train),validation_records=len(val),removed_overlap_rows=int(overlap.sum()),
                  training_distribution=distribution(train),validation_distribution=distribution(val),
                  xgboost=metrics(y,p),coarse_distance_baseline=metrics(y,coarse),majority_baseline=metrics(y,majority),linear_physics_baseline=metrics(y,linear))
    for name in ['xgboost','coarse_distance_baseline','majority_baseline','linear_physics_baseline']:
        print(name, {k:result[name][k] for k in ['accuracy','balanced_accuracy','macro_f1']})
    report = classification_report(y,p,labels=[0,1,2],target_names=LEVELS,digits=6,zero_division=0)
    print(report)
    print(np.array(result['xgboost']['confusion_matrix']))
    write_json(OUT/'validation_metrics.json',result)
    (OUT/'validation_report.txt').write_text(report,encoding='utf-8')
    val['ai_risk_label']=p
    val['ai_risk_level']=pd.Series(p,index=val.index).map(dict(enumerate(LEVELS)))
    val['correct_prediction']=val.risk_label.eq(p)
    val.to_csv(OUT/'validation_predictions.csv',index=False)
    ConfusionMatrixDisplay.from_predictions(y,p,labels=[0,1,2],display_labels=LEVELS,cmap='Blues',values_format='d')
    plt.title('XGBoost — July temporal validation')
    plt.tight_layout()
    plt.savefig(OUT/'validation_confusion_matrix.png', dpi=200)
    plt.close()


#Save the final model, settings and feature importance.
def save_final_model(final, df):
    MODELS.mkdir(parents=True,exist_ok=True)
    final.save_model(MODELS/'xgboost_risk_model.json')
    write_json(MODELS/'model_config.json',dict(model_type='XGBoost',features=FEATURES,class_mapping=dict(enumerate(LEVELS)),
        risk_thresholds_km=dict(high=HIGH_RISK_DISTANCE,medium=MEDIUM_RISK_DISTANCE),random_state=SEED,
        experimental_model=True,label_source='SGP4 refined distance rules',training_records=len(df),
        training_months=[1,2,6,7],training_year=2026,parameters=PARAMS,
        probability_note='Scores from balanced training are not calibrated collision probabilities',
        independent_testing_completed=False))
    importance=pd.DataFrame({'feature':FEATURES,'importance':final.feature_importances_}).sort_values('importance',ascending=False)
    importance.to_csv(OUT/'feature_importance.csv',index=False)
    print('\nFinal model feature importance:\n',importance.to_string(index=False))
    print('Final model saved:',MODELS/'xgboost_risk_model.json')
    print('Independent testing is separate from this training run.')

def run_training():
    OUT.mkdir(parents=True,exist_ok=True)
    df = recover()
    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Invalid features")
    expected = np.select([df.min_separation_km.le(1),df.min_separation_km.le(10)],[2,1],default=0)
    if not np.array_equal(expected,df.risk_label):
        raise ValueError("Invalid labels")
    write_json(OUT/"feature_columns.json",FEATURES)
    train, val, overlap = split_dataset(df)
    print('Training development model...',flush=True)
    model = fit(train)
    evaluate_model(model, train, val, overlap)
    print('Refitting final model on all balanced training records...',flush=True)
    final = fit(df)
    save_final_model(final, df)


if __name__=='__main__':
    run_training()
