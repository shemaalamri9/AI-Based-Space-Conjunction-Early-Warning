import streamlit as st
import base64
import subprocess
import sys
import json
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime, timezone

# Page configuration
st.set_page_config(
    page_title="Satellite Early Warning System",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": None
    }
)

BASE_DIR = Path(__file__).parent

COLUMN_MAP = {
    "satellite_id": "Satellite",
    "debris_id": "Debris",
    "tca": "TCA (UTC)",
    "min_separation_km": "Min Distance (km)",
    "final_risk_level": "Risk Level",
    "ai_risk_level": "AI Risk Level",
    "risk_level": "Reference Risk",
    "alert_required": "Alert Required",
    "requires_review": "Requires Review",
    "prediction_start": "Prediction Start",
    "time_to_tca_minutes": "Time from Start (min)",
    "relative_speed_km_s": "Relative Speed (km/s)",
    "alert_type": "Alert Type",
    "record_status": "Record Status"
}
REQUIRED_COLUMNS = list(COLUMN_MAP.values())

VALID_RISK_LEVELS = ["High", "Medium", "Low", "Unverified"]

RISK_COLORS = {
    "High": "#D68B85",
    "Medium": "#D4B577",
    "Low": "#86B9A5",
    "Unknown": "#A3ADB7",
    "Unverified": "#A99BCB"
}

# Apply custom styling
css = (BASE_DIR / "assets" / "style.css").read_text(
    encoding="utf-8"
)

def local_design_css():
    assets = BASE_DIR / "assets"
    rules = []
    for family, filename in [("Fraunces", "Fraunces_72pt-Regular.ttf"), ("Share Tech", "ShareTech-Regular.ttf"), ("Bitcount Single", "BitcountSingle-Regular.ttf")]:
        path = assets / "fonts" / filename
        if path.exists():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            rules.append(f"@font-face {{font-family:'{family}';src:url(data:font/ttf;base64,{encoded}) format('truetype');font-display:swap;}}")
    background = assets / "Main background.jpg"
    if background.exists():
        encoded = base64.b64encode(background.read_bytes()).decode("ascii")
        rules.append(f'.stApp {{background-image:linear-gradient(90deg,rgba(8,13,22,.85),rgba(8,13,22,.48)),url(data:image/jpeg;base64,{encoded}) !important; background-size:cover !important; background-position:center !important; background-attachment:fixed !important;}}')
    return "\n".join(rules)

st.markdown(f"<style>{local_design_css()}\n{css}</style>", unsafe_allow_html=True)

# load backend results only when the file changes
@st.cache_data(show_spinner="Loading conjunctions...")
def load_approaches(csv_path, modified):
    data = pd.read_csv(csv_path, usecols=list(COLUMN_MAP))
    data = data.rename(columns=COLUMN_MAP)
    for column in ["TCA (UTC)", "Prediction Start"]:
        data[column] = pd.to_datetime(data[column], format="ISO8601", utc=True)
    return data


# load data for the dashboard
def load_dashboard():
    global approaches_data, invalid_mask, valid_data
    csv_path = BASE_DIR / "outputs" / "inference" / "dashboard_data.csv"
    if not csv_path.exists():
        st.error("Run python main.py to generate dashboard data first.")
        st.stop()

    try:
        approaches_data = load_approaches(csv_path, csv_path.stat().st_mtime_ns)
    except Exception as error:
        st.error(f"Unable to load backend results: {error}")
        st.stop()

    invalid_mask = (
        approaches_data[[c for c in REQUIRED_COLUMNS if c != "AI Risk Level"]].isna().any(axis=1)
        | ~approaches_data["Risk Level"].isin(VALID_RISK_LEVELS)
        | ~approaches_data["Min Distance (km)"].between(0, float("inf"), inclusive="left")
    )
    valid_data = approaches_data.loc[~invalid_mask].copy()
    valid_data["AI Risk Level"] = valid_data["AI Risk Level"].fillna("Not evaluated")
    valid_data = valid_data.sort_values(["Alert Required", "Min Distance (km)"], ascending=[False, True])


# Format dashboard values
def display_text(value):
    if pd.isna(value) or not str(value).strip():
        return "Unavailable"

    return str(value)


def display_distance(value):
    if pd.isna(value):
        return "Unavailable"

    return f"{float(value):g} km"


def display_tca(value):
    value = pd.to_datetime(value, utc=True, errors="coerce")

    if pd.isna(value):
        return "Unavailable"

    return value.strftime("%d %b %Y, %H:%M:%S UTC")


def get_remaining_time(tca):
    tca = pd.to_datetime(tca, utc=True, errors="coerce")

    if pd.isna(tca):
        return "Unavailable"

    seconds = (tca - datetime.now(timezone.utc)).total_seconds()

    if seconds <= 0:
        return "TCA Passed"

    hours, minutes = divmod(int(seconds // 60), 60)
    days, hours = divmod(hours, 24)

    if days > 0:
        return f"{days}d {hours}h {minutes}m"

    return f"{hours}h {minutes}m"


# Navigation
PAGES = ["Dashboard", "Run Prediction", "3D Visualization", "About"]


def show_navigation():
    with st.sidebar:
        st.markdown('<div class="brand-title">Navigation</div>', unsafe_allow_html=True)
        st.divider()
        page = st.radio("Navigation", PAGES, label_visibility="collapsed", key="main_navigation")
        st.divider()
        st.caption("University of Jeddah · Group 6")
    return page


# Mission overview
@st.fragment(run_every="5s")
def show_mission_overview():
    st.markdown("### Mission Overview")

    tracked = len(
        set(valid_data["Satellite"]).union(valid_data["Debris"])
    )

    high_count = int(
        valid_data["Risk Level"].eq("High").sum()
    )

    upcoming = valid_data[
        valid_data["TCA (UTC)"] > pd.Timestamp.now(tz="UTC")
    ]

    next_tca = (
        get_remaining_time(upcoming["TCA (UTC)"].min())
        if not upcoming.empty
        else "No upcoming TCA"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Objects in Encounters", f"{tracked:,}")
    col2.metric("Close Approaches", f"{len(valid_data):,}")
    col3.metric("High Risk Cases", high_count)

    with col4:
        with st.container(key="next_tca_card"):
            st.metric("Next TCA", next_tca)


# show warnings using the backend alert conditions
@st.fragment(run_every="5s")
def show_warnings():
    st.markdown("### Alerts & Warnings")
    alerts = valid_data[
        valid_data["Alert Required"]
    ]
    active = alerts[alerts["TCA (UTC)"] > pd.Timestamp.now(tz="UTC")]
    st.caption(f"Alerts: {len(alerts):,} | Active: {len(active):,} | Review required: {int(valid_data['Requires Review'].sum()):,}")
    if active.empty:
        st.info("No active alerts in this prediction dataset.")
    with st.expander("View high-risk warnings"):
        for _, row in alerts[alerts["Risk Level"].eq("High") | alerts["Reference Risk"].eq("High")].head(100).iterrows():
            status = "Historical" if row["TCA (UTC)"] <= pd.Timestamp.now(tz="UTC") else "Upcoming"
            st.warning(f"{status}: NORAD {row['Satellite']} and {row['Debris']} | {display_distance(row['Min Distance (km)'])} | {display_tca(row['TCA (UTC)'])}")
    with st.expander("View medium-risk warnings"):
        st.dataframe(alerts.loc[alerts["Alert Type"].eq("Medium Risk Warning"), ["Satellite", "Debris", "TCA (UTC)", "Min Distance (km)", "Risk Level"]].head(100), hide_index=True)
    with st.expander("View cases requiring review"):
        st.dataframe(alerts.loc[alerts["Requires Review"], ["Satellite", "Debris", "TCA (UTC)", "Min Distance (km)", "Risk Level"]].head(100), hide_index=True)
        st.caption("Showing up to 100 review cases.")


# Risk table styling
def style_risk(value):
    color = RISK_COLORS.get(value, "#A3ADB7")

    return f"color: {color}; font-weight: 500;"


# Close approaches table
def show_approaches_table(data):
    if data.empty:
        st.info("No close approaches match the selected filter.")
        return

    table = data[["Satellite", "Debris", "TCA (UTC)", "Min Distance (km)", "Risk Level"]].copy()

    for column in ["Satellite", "Debris"]:
        table[column] = table[column].fillna("Unavailable")

    table["TCA (UTC)"] = table["TCA (UTC)"].apply(display_tca)

    table["Min Distance (km)"] = table[
        "Min Distance (km)"
    ].apply(display_distance)

    styled = (
        table.style
        .set_properties(
            **{
                "background-color": "#151E30",
                "color": "#E8ECEF",
                "border-color": "#344056"
            }
        )
        .map(style_risk, subset=["Risk Level"])
    )

    st.dataframe(
    styled,
    use_container_width=True,
    hide_index=True,
    height=350
)


# Risk distribution chart
def show_risk_distribution():
    st.markdown("### Risk Distribution")

    if valid_data.empty:
        st.info("No valid risk data is available.")
        return

    counts = (
        valid_data["Risk Level"]
        .value_counts()
        .reindex(VALID_RISK_LEVELS, fill_value=0)
    )

    total = int(counts.sum())

    fig = go.Figure(
        data=[
            go.Pie(
                labels=VALID_RISK_LEVELS,
                values=counts.tolist(),
                hole=0.76,
                sort=False,
                direction="clockwise",
                marker=dict(
                    colors=[
                        RISK_COLORS[level]
                        for level in VALID_RISK_LEVELS
                    ],
                    line=dict(
                        color="#151E30",
                        width=2
                    )
                ),
                textinfo="none",
                hovertemplate=(
                    "%{label} Risk<br>"
                    "%{value} Cases<br>"
                    "%{percent}<extra></extra>"
                ),
                showlegend=False
            )
        ]
    )

    fig.update_layout(
        template="none",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Share Tech, sans-serif",
            color="#E8ECEF"
        ),
        margin=dict(l=10, r=10, t=10, b=10),
        height=210,
        annotations=[
            dict(
                text=f"<b>{total:,}</b>",
                x=0.5,
                y=0.55,
                font=dict(size=32, color="#E9E6DF", family="Bitcount Single, monospace"),
                showarrow=False
            ),
            dict(
                text="Total Cases",
                x=0.5,
                y=0.39,
                font=dict(size=12, color="#A3ADB7"),
                showarrow=False
            )
        ]
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,
            "scrollZoom": False
        }
    )

    for level in VALID_RISK_LEVELS:
        count = int(counts[level])
        percentage = count / total * 100

        st.markdown(
            f"""
            <div class="risk-legend">
                <div class="risk-legend-label">
                    <span class="risk-dot"
                    style="background:{RISK_COLORS[level]}">
                    </span>
                    <span>{level}</span>
                </div>
                <span>{count} ({percentage:.4f}%)</span>
            </div>
            """,
            unsafe_allow_html=True
        )


# Risk assessment
def show_risk_assessment(row, selected):
    if invalid_mask.loc[selected]:
        st.warning(
            "Incomplete or invalid data. "
            "Risk assessment cannot be verified."
        )
        return

    risk = row["Risk Level"]

    if row["Requires Review"] or risk == "Unverified":
        st.warning("Review required: this encounter has not been verified. Its distance is provisional.")
        return

    if row["TCA (UTC)"] <= pd.Timestamp.now(tz="UTC"):
        st.info(
            f"The predicted TCA has passed. "
            f"Recorded risk classification: {risk}."
        )

    elif risk == "High":
        st.error(
            "High Risk: Potential close approach requires attention."
        )

    elif risk == "Medium":
        st.warning(
            "Medium Risk: Monitor this close approach carefully."
        )

    elif risk == "Low":
        st.success(
            "Low Risk: Low risk classification."
        )


# Selected close approach details
@st.fragment(run_every="5s")
def show_approach_details(filtered):
    with st.container(border=True, key="details_panel"):
        st.markdown("### Close Approach Details")

        if filtered.empty:
            st.info("No close approach is available for selection.")
            return

        options = filtered.index.tolist()

        if st.session_state.get("selected_approach") not in options:
            st.session_state.selected_approach = options[0]

        selected = st.selectbox(
            "Select a Close Approach",
            options,
            format_func=lambda i: (
                f"{display_text(filtered.loc[i, 'Satellite'])}"
                f" — "
                f"{display_text(filtered.loc[i, 'Debris'])}"
                f" | {display_tca(filtered.loc[i, 'TCA (UTC)'])}"
            ),
            key="selected_approach"
        )

        if selected is None:
            return

        row = filtered.loc[selected]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Satellite",
            display_text(row["Satellite"])
        )

        col2.metric(
            "Space Debris",
            display_text(row["Debris"])
        )

        col3.metric(
            "Minimum Distance",
            display_distance(row["Min Distance (km)"])
        )

        col4, col5, col6 = st.columns(3)

        with col4:
            risk = row["Risk Level"]
            color = RISK_COLORS.get(risk, "#A3ADB7")

            st.markdown(
                f"""
                <div class="detail-risk-label">Risk Level</div>
                <div class="detail-risk-value"
                style="color:{color}">{risk}</div>
                """,
                unsafe_allow_html=True
            )

        with col5:
            st.metric(
                "Time of Closest Approach",
                display_tca(row["TCA (UTC)"])
            )

        with col6:
            st.metric(
                "Time Remaining",
                get_remaining_time(row["TCA (UTC)"])
            )

        st.caption(f"AI classification: {row['AI Risk Level']} | Reference risk: {row['Reference Risk']} | Relative speed: {row['Relative Speed (km/s)']:.3f} km/s | Time from prediction start: {row['Time from Start (min)']:.2f} min")
        if row["Requires Review"]:
            st.warning("This encounter requires additional review.")
        show_risk_assessment(row, selected)


# Dashboard page
def show_dashboard():
    load_dashboard()
    st.markdown('<div class="mission-hero"><div class="brand-kicker">MISSION OVERVIEW / EARTH ORBIT</div><h1>Satellite Early Warning System</h1><p>Conjunction monitoring &amp; risk prioritization</p></div>', unsafe_allow_html=True)

    if invalid_mask.any():
        st.warning(
            f"{int(invalid_mask.sum())} incomplete or invalid "
            "record(s). These records are excluded from summary metrics."
        )

    settings_path = BASE_DIR / "outputs" / "inference" / "prediction_settings.json"
    if settings_path.exists():
        try:
            settings = json.loads(settings_path.read_text())
            st.caption(f"Prediction window: {display_tca(settings['prediction_start'])} to {display_tca(settings['prediction_end'])} | Selected: {settings['satellites']} satellites, {settings['debris']} debris")
            if pd.Timestamp(settings["prediction_end"]) <= pd.Timestamp.now(tz="UTC"):
                st.info("Prediction window has ended. Run a new prediction with fresh TLE data for current monitoring.")
        except (ValueError, KeyError, OSError):
            st.warning("Prediction settings unavailable.")
    show_mission_overview()
    show_warnings()

    table_column, chart_column = st.columns([2.5, 1])

    with table_column:
        with st.container(border=True, key="approaches_panel"):
            st.markdown("### Detected Close Approaches")

            risk_filter = st.radio(
                "Filter by Risk Level",
                ["All", *VALID_RISK_LEVELS],
                horizontal=True,
                key="risk_filter",
                label_visibility="collapsed"
            )

            if risk_filter == "All":
                filtered = valid_data
            else:
                filtered = valid_data[
                    valid_data["Risk Level"] == risk_filter
                ]

            page_size = 100
            page_count = max(1, (len(filtered) + page_size - 1) // page_size)
            page = st.number_input("Page", min_value=1, max_value=page_count, value=1, step=1, key=f"page_{risk_filter}_{page_count}")
            start = (int(page) - 1) * page_size
            visible = filtered.iloc[start:start + page_size]
            st.caption(f"{len(filtered):,} matching encounters | Page {page} of {page_count:,}")
            show_approaches_table(visible)

    with chart_column:
        with st.container(border=True, key="distribution_panel"):
            show_risk_distribution()

    show_approach_details(visible)



# About page
def show_about():
    st.title("About Us")

    with st.container(border=True, key="project_idea_panel"):
        st.markdown("### Project Idea")

        st.write(
            "Our graduation project aims to develop an AI-based "
            "early warning and risk prioritization system for "
            "satellite and space debris conjunctions. "
            "By combining orbital data and machine learning, "
            "the system detects potential close approaches, "
            "compares XGBoost predictions with distance-based risk labels, and provides early warnings through "
            "an interactive dashboard to support space safety. Displayed risk levels use the more conservative of the AI and distance-based classifications. Unverified cases are flagged separately."
        )

    with st.container(border=True, key="features_panel"):
        st.markdown("### Dashboard Features")

        st.markdown(
            """
            - Satellite–Debris Conjunction Detection
            - Customisable Prediction Settings
            - AI-Based Risk Classification
            - Risk-Level Filtering
            - Minimum Separation Distance Analysis
            - Time of Closest Approach (TCA)
            - Relative Velocity Analysis
            - Early Warning Alerts
            - Risk Distribution Visualisation
            - Interactive 3D Orbital Visualisation
            - Orbital Simulation and Replay
            """
        )

    st.caption("Research prototype: SGP4/TLE screening is limited to selected objects and the prediction window. Risk labels are based on separation distance, not collision probability. No operational safety guarantee is provided.")
    with st.container(border=True, key="team_panel"):
        st.markdown("### Developed By")

        students = [
            "Hutaf Nofal",
            "Shimaa Alamri",
            "Joud Aljohani",
            "Wedian Dous",
            "Lareen Sumily"
        ]

        for student in students:
            st.write(student)

        st.divider()

        st.write("Supervised by Dr. Areej Alshutayri")

        st.caption("Department of Computer Science & Artificial Intelligence")
        st.caption("University of Jeddah")


# run a new prediction

def show_run_prediction():
    st.title("Run Prediction")
    with st.form("prediction_form"):
        satellites = st.number_input("Satellites", 1, 1500, 100)
        debris = st.number_input("Debris", 1, 3000, 200)
        hours = st.number_input("Prediction hours", 1, 24, 2)
        run = st.form_submit_button("Run prediction")
    if run:
        st.session_state.prediction_failed = True
        with st.spinner("Running prediction..."):
            result = subprocess.run(
                [sys.executable, str(BASE_DIR / "main.py"),
                 "--satellites", str(satellites), "--debris", str(debris),
                 "--hours", str(hours)], cwd=BASE_DIR,
                capture_output=True, text=True, errors="replace"
            )
        st.session_state.prediction_log = result.stdout + result.stderr
        st.session_state.prediction_failed = result.returncode != 0
        st.cache_data.clear()
    if "prediction_log" in st.session_state:
        if st.session_state.prediction_failed:
            st.error("Prediction failed. Check the output below.")
        else:
            st.success("Prediction completed. Open Dashboard to view results.")
        with st.expander("Program output"):
            st.code(st.session_state.prediction_log)


page = show_navigation()
if page == "Dashboard":
    if st.session_state.get("prediction_failed", False):
        st.error("The last prediction failed. Run a successful prediction before viewing results.")
    else:
        show_dashboard()
elif page == "Run Prediction":
    show_run_prediction()
elif page == "3D Visualization":
    if st.session_state.get("prediction_failed", False):
        st.error("Run a successful prediction first.")
    else:
        from visualization import show_visualization
        show_visualization()
else:
    show_about()
