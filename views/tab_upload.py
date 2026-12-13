"""Data → Upload & Overview: load a CSV or the sample data and show the dataset overview."""
from pathlib import Path

import pandas as pd
import streamlit as st

from modules.ml_engine import MLEngine
from modules import csv_loader, privacy
from views.common import _color_missing, safe_dataframe
from views.state import DEFAULTS as _defaults


def render(settings) -> None:
    preprocessor = st.session_state.preprocessor
    st.markdown("### 📂 Upload Your Dataset")

    uploaded_file = st.file_uploader(
        "Drag & drop your CSV file here or click to browse",
        key=f"uploader_{st.session_state.get('uploader_n', 0)}",
        type=["csv"],
        help="Supports CSV files up to 200MB",
        label_visibility="visible"
    )

    st.caption("🔒 Your file is processed in memory for this session only. StatsPro does not save it "
               "or write it to a database. For confidential data, run the app on your own computer.")
    st.markdown("**No data? Try our sample dataset:**")
    if st.button("📊 Load Sample Dataset (Restaurant Tips)", type="secondary"):
        # Bundled copy: works offline and behind firewalls (seaborn's loader downloads from GitHub).
        sample_df = pd.read_csv(Path(__file__).parent.parent / "data" / "tips.csv")
        for _c in ('sex', 'smoker', 'day', 'time'):
            sample_df[_c] = sample_df[_c].astype('category')
        sample_df['tip_percentage'] = (sample_df['tip'] / sample_df['total_bill']) * 100
        sample_df['is_weekend'] = sample_df['day'].isin(['Sat', 'Sun']).astype(int)
        sample_df['party_size_category'] = pd.cut(
            sample_df['size'], bins=[0, 2, 4, 10], labels=['Small', 'Medium', 'Large']
        )
        st.session_state.uploaded_df = sample_df
        st.session_state.loaded_file_name = "sample_tips.csv"
        for k in ['cleaned_df', 'overview', 'stats_results', 'stats_problems', 'insights',
                  'figures', 'pdf_bytes', 'cleaning_log', 'outlier_counts',
                  'ml_results', 'ml_target', 'ml_best_model']:
            st.session_state[k] = _defaults.get(k, None)
        st.session_state.overview = preprocessor.get_overview(sample_df)
        st.session_state.ml_engine = MLEngine()
        st.rerun()

    st.markdown("---")

    if uploaded_file is not None or st.session_state.uploaded_df is not None:
        if uploaded_file is not None and uploaded_file.name != st.session_state.loaded_file_name:
            for k, v in _defaults.items():
                if k not in ('preprocessor', 'analyzer', 'visualizer',
                             'insights_gen', 'pdf_gen', 'ml_engine'):
                    st.session_state[k] = v
            st.session_state.loaded_file_name = uploaded_file.name
            st.session_state.ml_engine = MLEngine()

        try:
            if uploaded_file is not None:
                df = csv_loader.read_csv(uploaded_file)
                st.session_state.uploaded_df = df
                st.session_state.overview = preprocessor.get_overview(df)

            df      = st.session_state.uploaded_df
            overview = st.session_state.overview
            _pii = privacy.pii_columns(df)
            if _pii:
                st.warning("**This file may contain personal data:** "
                           + ", ".join(f"`{c}` ({why})" for c, why in _pii[:8])
                           + ". You rarely need these for statistics. Consider removing or anonymising them "
                             "before uploading, and make sure you have permission to use this data.")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("📋 Total Rows",      f"{overview['rows']:,}")
            col2.metric("📌 Total Columns",   f"{overview['columns']}")
            col3.metric("✅ Complete Rows %", f"{100 - overview['missing_percentage']:.1f}%")
            col4.metric("⚠️ Missing Values",  f"{overview['total_missing']:,}")

            st.markdown("---")
            st.markdown("### Data Preview")
            safe_dataframe(df.head(100), width="stretch")

            st.markdown("### Missing Values Analysis")
            if not overview['missing_table'].empty:
                safe_dataframe(
                    overview['missing_table'].style.map(
                        _color_missing, subset=['Missing Percentage']
                    ),
                    width="stretch"
                )
            else:
                st.success("✅ No missing values detected.")

            st.markdown("---")
            st.markdown("### Data Quality Score")
            quality = overview['quality_score']
            color   = '#1E8449' if quality >= 80 else '#F0A500' if quality >= 50 else '#C0392B'
            label   = ('Excellent — ready for analysis' if quality >= 80 else
                       'Good — minor cleaning recommended' if quality >= 50 else
                       'Needs attention — significant issues detected')
            st.markdown(f"""
            <div style="background:white;border-radius:16px;padding:30px;text-align:center;
                border:2px solid {color};">
                <div class="sp-score" style="font-size:48px;font-weight:800;color:{color};
                    font-family:'JetBrains Mono',monospace;">{quality:.0f}/100</div>
                <div style="font-size:16px;color:#6C757D;margin-top:10px;">{label}</div>
            </div>
            """, unsafe_allow_html=True)

        except csv_loader.CSVError as e:
            st.session_state.uploaded_df = None
            st.session_state.overview = None
            st.error(f"Could not read this file: {e}")
        except Exception as e:
            st.session_state.uploaded_df = None
            st.session_state.overview = None
            st.error(f"Could not process this file ({type(e).__name__}). Check that it is a valid CSV and try again.")
    else:
        st.info("👆 Upload a CSV file or click 'Load Sample Dataset' to get started!")
