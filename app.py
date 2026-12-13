"""StatsPro: upload a CSV and get EDA, statistical tests, ML models and a PDF report.

This file only builds the page. Each tab is drawn by a render() function in views/,
and the analysis itself lives in modules/.
"""
import streamlit as st

from views import layout, sidebar, state
from views.common import _guard
from views import (
    tab_upload, tab_preprocessing, tab_eda, tab_stat_tests, tab_visualizations, tab_insights,
    tab_pdf_report, tab_ml_studio, tab_assumption_doctor, tab_writeup, tab_review, tab_about,
)

# ── Page configuration ──────────────────────────────────────────
st.set_page_config(
    page_title="StatsPro — AI-Powered Statistical Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto"  # open on computers, closed on phones
)

layout.load_css()
state.init_state()
settings = sidebar.render()
layout.hero()
tabs = layout.make_tabs()

# Each section keeps its original index; layout.make_tabs() decides where it is shown.
SECTIONS = [
    tab_upload,             # 0 Upload & Overview
    tab_preprocessing,      # 1 Preprocessing
    tab_eda,                # 2 EDA
    tab_stat_tests,         # 3 Statistical Tests
    tab_visualizations,     # 4 Visualizations
    tab_insights,           # 5 AI Insights
    tab_pdf_report,         # 6 PDF Report
    tab_ml_studio,          # 7 ML Studio
    tab_assumption_doctor,  # 8 Assumption Doctor
    tab_writeup,            # 9 Write-up
    tab_review,             # 10 Statistician Review
    tab_about,              # 11 About
]
for container, section in zip(tabs, SECTIONS):
    with container, _guard():
        section.render(settings)

layout.footer()
