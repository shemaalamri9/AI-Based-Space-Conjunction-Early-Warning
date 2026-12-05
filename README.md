# AI-Based Early Warning and Risk Prioritization System for Satellite and Space Debris Conjunctions

## Overview

A senior Computer Science project developed at the University of Jeddah.

The system detects potential close approaches between satellites and space debris using TLE orbital data, SGP4 propagation, and machine learning.

## Features

- TLE data preprocessing and validation
- SGP4 orbital propagation
- Encounter detection and numerical refinement
- XGBoost risk classification
- Risk prioritization and warning generation
- Interactive Streamlit dashboard
- 3D orbital visualization using CesiumJS

## Technologies

Python, NumPy, Pandas, SciPy, SGP4, Scikit-learn, XGBoost, Streamlit, Plotly, and CesiumJS.

## Installation

Install the required Python libraries:

    python -m pip install -r requirements.txt

## Data Preparation

Obtain TLE orbital data from Space-Track:
https://www.space-track.org/

Create the following directory:

    data/inference/raw/

Place the following files inside it:

- gp_satellites.tle
- gp_debris.tle

The datasets and generated outputs are not included in this repository.

## Running the System

Launch the dashboard:

    python -m streamlit run app.py

Alternatively, run the prediction pipeline:

    python main.py --satellites 100 --debris 200 --hours 2

## Model Performance

The XGBoost model was trained on 17,520 balanced instances.

Independent testing results:

- Balanced accuracy: 99.8792%
- Macro F1-score: 0.9663
- High-risk recall: 100%

The linear physics-based baseline outperformed the XGBoost model.

## Limitations

Risk levels are based on estimated minimum separation distances rather than collision probabilities.

This project is an academic decision-support prototype and is not intended to replace operational collision assessment systems.

## Authors

- Shimaa Alamri
- Hutaf Nofal
- Wedian Dous
- Lareen Sumily
- Joud Aljuhani

University of Jeddah
College of Computer Science and Engineering
Senior Project - 2026
