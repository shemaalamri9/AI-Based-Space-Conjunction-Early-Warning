# 
# Responsible students:
# - Joud Aljohani – 2314416
#
# Description:
# This code generates local warnings for the dashboard.
# Main tasks:
# 1. Combine predicted and rejected conjunctions.
# 2. Assign alert types and priorities.
# 3. Check event times and review flags.
# 4. Create warning messages and save results.
# Input: Risk predictions and rejected conjunctions.
# Output: Dashboard data, alerts and JSON summary.
# No external notifications are sent.
#

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / 'outputs' / 'inference'


#Keep rejected records visible without assigning an AI prediction.
def prepare_records(predictions, rejected):
    validated = predictions.copy()
    unverified = rejected.copy()
    validated['record_status'] = 'Validated'
    unverified['record_status'] = 'Review Required'
    unverified['requires_review'] = True
    for col in ['ai_risk_label','low_class_score','medium_class_score','high_class_score','ai_rule_agreement','final_risk_label']:
        unverified[col] = np.nan
    unverified['ai_risk_level'] = 'Not evaluated'
    unverified['final_risk_level'] = 'Unverified'
    df = pd.concat([validated, unverified],ignore_index=True)
    starts = pd.to_datetime(df['prediction_start'],utc=True,errors='coerce')
    if len(df) and (starts.isna().any() or starts.nunique()!=1):
        raise ValueError('Input files must belong to the same prediction run')
    return df


#Parse TCA and flag uncertain records.
def check_review_flags(df):
    df['tca'] = pd.to_datetime(df['tca'],utc=True,errors='coerce',format='mixed')
    flag_values = {'true': True, 'false': False, '1': True, '0': False}
    review = df['requires_review'].astype(str).str.lower().map(flag_values)
    review = review.fillna(True) | df['tca'].isna()
    df['requires_review'] = review


#Assign warning types in priority order.
def assign_priorities(df):
    review = df['requires_review']
    high = df['ai_risk_level'].eq('High') | df['risk_level'].eq('High') | df['final_risk_level'].eq('High')
    medium = df['ai_risk_level'].eq('Medium') | df['risk_level'].eq('Medium') | df['final_risk_level'].eq('Medium')
    
    conditions = [high, review, medium]
    df['alert_type'] = np.select(conditions,['High Risk Warning','Review Required','Medium Risk Warning'],default='No Alert')
    df['priority'] = np.select(conditions,['Critical','Review','Warning'],default='Normal')
    df['priority_rank'] = np.select(conditions,[0,1,2],default=3)
    df['alert_required'] = high | review | medium


#Check whether an encounter is upcoming or historical.
def update_event_status(df, now):
    df['current_time_to_tca_minutes'] = (df['tca']-now).dt.total_seconds()/60
    df['event_status'] = np.select([df['tca'].isna(),df['tca']>now],['Unknown','Upcoming'],default='Historical')
    df['active_alert'] = df['alert_required'] & df['event_status'].eq('Upcoming')
    df['review_pending'] = df['requires_review']
    df['alert_generated_at'] = now.isoformat()


#Create messages only for records that need an alert.
def create_alert_messages(df):
    df['alert_message'] = ''
    for i,row in df[df['alert_required']].iterrows():
        message = (f"{row.alert_type}: Satellite {row.satellite_id}, debris {row.debris_id}. "
                   f"AI: {row.ai_risk_level}; reference: {row.risk_level}. "
                   f"Estimated separation: {row.min_separation_km:.3f} km. TCA: {row.tca}. "
                   f"Status: {row.event_status}.")
        if row.requires_review:
            message += ' Validation or refinement review required; risk and TCA may be uncertain.'
        df.at[i,'alert_message'] = message


#Run all alert generation steps.
def generate_alerts(predictions, rejected, current_time=None):
    now = pd.Timestamp.now(tz='UTC') if current_time is None else pd.Timestamp(current_time)
    if now.tzinfo is None:
        raise ValueError('Current time must be timezone-aware')
    df = prepare_records(predictions, rejected)
    check_review_flags(df)
    assign_priorities(df)
    update_event_status(df, now)
    create_alert_messages(df)
    return df.sort_values(['priority_rank','tca'],na_position='last').reset_index(drop=True)


#Read input files and save dashboard results.
def alert_generation():
    predictions = pd.read_csv(OUTPUT_DIR/'risk_predictions.csv')
    rejected = pd.read_csv(OUTPUT_DIR/'rejected_conjunctions.csv')
    df = generate_alerts(predictions, rejected)
    alerts = df[df.alert_required].copy()
    active = alerts[alerts.active_alert].copy()
    summary = dict(total_encounters=len(df), ai_predictions=len(predictions), rejected_records=len(rejected),
                   requires_review=int(df.requires_review.sum()), total_alerts=len(alerts),
                   active_alerts=len(active), alert_distribution=alerts.alert_type.value_counts().to_dict(),
                   event_status=df.event_status.value_counts().to_dict(),
                   generated_at=pd.Timestamp.now(tz='UTC').isoformat())
    for name,frame in [('dashboard_data',df),('alerts',alerts),('active_alerts',active)]:
        target=OUTPUT_DIR/f'{name}.csv'
        temporary_path = target.with_suffix('.tmp')
        frame.to_csv(temporary_path, index=False)
        temporary_path.replace(target)
    target = OUTPUT_DIR / 'alert_summary.json'
    temporary_path = target.with_suffix('.tmp')
    temporary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    temporary_path.replace(target)
    print('Alert generation completed.')
    print(json.dumps(summary,indent=2))
    return summary

if __name__ == '__main__':
    alert_generation()
