"""Session state: default values and the per-session analysis objects."""
import streamlit as st

from modules.preprocessor import DataPreprocessor
from modules.statistics import StatisticalAnalyzer
from modules.visualizer import Visualizer
from modules.insights import InsightsGenerator
from modules.pdf_generator import PDFReportGenerator
from modules.ml_engine import MLEngine

DEFAULTS = {
    'uploaded_df':    None,
    'cleaned_df':     None,
    'overview':       None,
    'stats_results':  None,
    'stats_problems': [],
    'insights':       None,
    'figures':        [],
    'pdf_bytes':      None,
    'cleaning_log':   [],
    'outlier_counts': {},
    'loaded_file_name': None,
    'ml_results':     None,
    'ml_target':      None,
    'ml_best_model':  None,
    'preprocessor':   None,
    'analyzer':       None,
    'visualizer':     None,
    'insights_gen':   None,
    'pdf_gen':        None,
    'ml_engine':      None,
}


def init_state() -> None:
    """Fill in missing session keys and create the analysis objects once per session."""
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if st.session_state.preprocessor is None:
        st.session_state.preprocessor  = DataPreprocessor()
    if st.session_state.analyzer is None:
        st.session_state.analyzer      = StatisticalAnalyzer()
    if st.session_state.visualizer is None:
        st.session_state.visualizer    = Visualizer()
    if st.session_state.insights_gen is None:
        st.session_state.insights_gen  = InsightsGenerator()
    if st.session_state.pdf_gen is None:
        st.session_state.pdf_gen       = PDFReportGenerator()
    if st.session_state.ml_engine is None:
        st.session_state.ml_engine     = MLEngine()
    st.session_state.ml_engine = MLEngine.adopt(st.session_state.ml_engine)
