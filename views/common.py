"""Helpers shared by several tabs: table colouring, safe tables, the per-tab guard."""
import contextlib
import traceback as _tb

import pandas as pd
import streamlit as st

from modules import advisor


# ── Styler helpers ───────────────────────────────────────────────
def _green(val):
    return 'background-color: #D5F5E3; color: #1E8449' if val is True else ''

def _color_missing(val):
    if val > 20: return 'background-color: #FADBD8; color: #C0392B; font-weight: bold'
    if val > 5:  return 'background-color: #FFF3CD; color: #F0A500; font-weight: bold'
    return 'background-color: #D5F5E3; color: #1E8449; font-weight: bold'

def _color_vif(val):
    try:
        v = float(val)
    except Exception:
        return ''
    if v < 5:  return 'background-color: #D5F5E3; color: #1E8449'
    if v < 10: return 'background-color: #FFF3CD; color: #F0A500'
    return 'background-color: #FADBD8; color: #C0392B'

def _color_effect(val):
    mapping = {
        'Negligible': 'color: #6C757D',
        'Small':      'color: #F0A500',
        'Medium':     'color: #1B4F72; font-weight:600',
        'Large':      'color: #1E8449; font-weight:700',
        'Very Large': 'color: #C0392B; font-weight:700',
    }
    return mapping.get(str(val), '')

def _color_fdr(val):
    return 'background-color: #D5F5E3; color: #1E8449' if val is True else \
           'background-color: #FADBD8; color: #C0392B' if val is False else ''

def _sig_col(df):
    return 'Sig. after FDR' if 'Sig. after FDR' in df.columns else 'Significant'

def _corr_col(df):
    return 'Correlation (r)' if 'Correlation (r)' in df.columns else 'Correlation'

def _safe_col_stats(series):
    if series is None or len(series) == 0:
        return 0.0, 1.0, 0.0
    clean = series.dropna()
    if clean.empty:
        return 0.0, 1.0, 0.0
    try:
        return float(clean.min()), float(clean.max()), float(clean.mean())
    except Exception:
        return 0.0, 1.0, 0.0


# ── Safety nets: one bad dataset must never take the whole page down ──
def safe_dataframe(data, **kwargs):
    """st.dataframe that falls back to the unstyled table if styling fails."""
    try:
        return st.dataframe(data, **kwargs)
    except Exception:
        plain = getattr(data, "data", data)
        return st.dataframe(plain, **kwargs)


@contextlib.contextmanager
def _guard(section: str = "This section"):
    """Show a clear message instead of a stack trace if a tab fails on unusual data."""
    try:
        yield
    except Exception as exc:                      # Streamlit's rerun/stop signals are BaseExceptions
        _tb.print_exc()
        st.warning(f"{section} could not be completed for this dataset. "
                   "Other tabs are unaffected.")
        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")


@st.cache_data(show_spinner=False)
def _advisor_tables(df: pd.DataFrame):
    return advisor.group_comparisons(df), advisor.correlation_advice(df)
