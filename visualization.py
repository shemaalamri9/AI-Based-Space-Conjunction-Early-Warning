# 
# Responsible students:
# - Hutaf Nofal – 2312210
#
# Description:
# Display satellite and debris orbits in a local Cesium viewer.
# Main tasks:
# 1. Load prediction results and orbital records.
# 2. Calculate positions around the closest approach time.
# 3. Convert positions to approximate Earth-fixed coordinates.
# 4. Prepare replay data and display the 3D simulation.
# Input: Dashboard data, selected objects and local Cesium assets.
# Output: Interactive orbital replay in Streamlit.
# 

import json
import base64
import threading
import secrets
from collections import OrderedDict
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlsplit
from pathlib import Path
from datetime import timedelta

import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from sgp4.api import Satrec, jday
from sgp4.propagation import gstime

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'outputs' / 'inference'


#Serve the local Cesium build and replay HTML on the same loopback origin.
@st.cache_resource
def local_cesium_server():
    assets = ROOT / 'assets'
    pages = OrderedDict()
    lock = threading.Lock()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(assets), **kwargs)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path.startswith('/replay/'):
                with lock:
                    body = pages.get(path)
                if body is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path.startswith('/Cesium/'):
                super().do_GET()
            else:
                self.send_error(404)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, pages, lock


#Calculate approximate Earth-fixed positions in meters.
def orbit_points(row, times, start):
    record = Satrec.twoline2rv(row['tle_line1'], row['tle_line2'])
    points = []
    for time in times:
        jd, fr = jday(time.year, time.month, time.day, time.hour,
                      time.minute, time.second + time.microsecond / 1e6)
        error, position, velocity = record.sgp4(jd, fr)
        if error or not np.isfinite(position).all():
            raise ValueError('SGP4 could not calculate the selected orbit.')
        x, y, z = position
        angle = gstime(jd + fr)
        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)

        #Rotate the coordinates and convert kilometers to meters.
        earth_x = float((cos_angle*x + sin_angle*y)*1000)
        earth_y = float((-sin_angle*x + cos_angle*y)*1000)
        earth_z = float(z*1000)
        elapsed_seconds = (time - start).total_seconds()
        points.extend([elapsed_seconds, earth_x, earth_y, earth_z])
    return points


#Check that the TLE epochs match the selected encounter.
def validate_orbital_records(objects, row):
    for id_col, epoch_col in [('satellite_id', 'satellite_epoch'),
                              ('debris_id', 'debris_epoch')]:
        obj = objects.loc[row[id_col]]
        if pd.to_datetime(obj['epoch'], utc=True) != pd.to_datetime(row[epoch_col], utc=True):
            raise ValueError('Selected orbital records do not match this prediction. Run a new prediction.')


#Display the selected encounter information.
def show_encounter_details(row, tca):
    ai_column, reference_column, distance_column = st.columns(3)
    ai_column.metric('AI risk', str(row['ai_risk_level']) if pd.notna(row['ai_risk_level']) else 'Not evaluated')
    reference_column.metric('Reference risk', row['risk_level'])
    distance_column.metric('Minimum distance', f"{row['min_separation_km']:.3f} km")
    st.write('TCA:', tca.isoformat())
    if row['final_risk_level'] == 'Unverified' or row['requires_review']:
        st.warning('Review required: provisional closest approach; AI classification is not verified.')
    st.caption('Green: satellite. Red: debris. The 90-minute replay may extend outside the screening window. Earth rotation is approximate.')


#Prepare the HTML and publish the replay on the local server.
def display_replay(data):
    html = (ROOT / 'assets' / 'orbit.html').read_text(encoding='utf-8')
    font_path = ROOT / 'assets' / 'fonts' / 'ShareTech-Regular.ttf'
    font_css = ''
    if font_path.exists():
        encoded = base64.b64encode(font_path.read_bytes()).decode('ascii')
        font_css = "@font-face{font-family:'Share Tech';src:url(data:font/ttf;base64," + encoded + ") format('truetype');}"
    html = html.replace('__ORBIT_FONT_CSS__', font_css)
    cesium = ROOT / 'assets' / 'Cesium'
    required = ['Cesium.js', 'Widgets/widgets.css', 'Assets/Textures/NaturalEarthII/tilemapresource.xml']
    missing = [name for name in required if not (cesium / name).is_file()]
    if missing:
        st.error('Missing local Cesium files: ' + ', '.join(missing))
        return
    try:
        server, pages, lock = local_cesium_server()
    except OSError as error:
        st.error(f'Could not start local Cesium server: {error}')
        return
    body = html.replace('__ORBIT_DATA__', json.dumps(data).replace('<', '\\u003c')).encode('utf-8')
    path = '/replay/' + secrets.token_hex(16)
    with lock:
        pages[path] = body
        while len(pages) > 32:
            pages.popitem(last=False)
    components.iframe(f'http://127.0.0.1:{server.server_port}{path}', height=680)


#Show one encounter in Cesium.
def show_visualization():
    st.title('3D Visualization')
    try:
        encounters = pd.read_csv(OUTPUT / 'dashboard_data.csv')
        objects = pd.read_csv(OUTPUT / 'selected_objects.csv').set_index('norad_id')
    except (OSError, ValueError) as error:
        st.error(f'Run a successful prediction first: {error}')
        return
    if encounters.empty:
        st.info('No encounters to display.')
        return
    encounters = encounters.sort_values(['alert_required', 'min_separation_km'], ascending=[False, True])
    def encounter_label(index):
        encounter = encounters.loc[index]
        return (f"{encounter['satellite_id']} / {encounter['debris_id']} | "
                f"{encounter['final_risk_level']} | {encounter['min_separation_km']:.3f} km")

    selected = st.selectbox('Select a close approach', encounters.index.tolist(),
                            format_func=encounter_label)
    row = encounters.loc[selected]
    tca = pd.to_datetime(row['tca'], utc=True)
    start = tca - timedelta(minutes=45)
    end = tca + timedelta(minutes=45)
    times = pd.date_range(start, end, freq='30s')
    try:
        validate_orbital_records(objects, row)
        satellite = orbit_points(objects.loc[row['satellite_id']], times, start)
        debris = orbit_points(objects.loc[row['debris_id']], times, start)
    except (KeyError, ValueError) as error:
        st.error(str(error))
        return
    show_encounter_details(row, tca)
    data = dict(start=start.isoformat(), end=end.isoformat(), tca=tca.isoformat(),
                satellite=satellite, debris=debris, warning=bool(row['alert_required']),
                message=f"{row['alert_type']} | AI: {row['ai_risk_level']} | Reference: {row['risk_level']} | Distance: {row['min_separation_km']:.3f} km")
    display_replay(data)
