"""Data → Preprocessing: clean the data and compare before and after."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from modules.ml_engine import MLEngine
from modules import seal
from views.pro import has_pro, upgrade_card


def render(settings) -> None:
    preprocessor = st.session_state.preprocessor
    handle_outliers = settings.handle_outliers
    st.markdown("### ⚙️ Data Preprocessing")

    if st.session_state.uploaded_df is not None:
        df = st.session_state.uploaded_df
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Before Preprocessing")
            st.metric("Missing Values", f"{df.isnull().sum().sum():,}")
            st.metric("Duplicate Rows", f"{df.duplicated().sum():,}")
            st.metric("Total Rows",     f"{len(df):,}")

        if st.button("🚀 Run Preprocessing", key="preprocess_btn"):
            with st.spinner("Preprocessing data..."):
                cleaned_df, cleaning_log = preprocessor.clean(df)
                if handle_outliers:
                    cleaned_df, outlier_counts = preprocessor.handle_outliers(cleaned_df)
                else:
                    outlier_counts = {}
                st.session_state.cleaned_df     = cleaned_df
                st.session_state.cleaning_log   = cleaning_log
                st.session_state.outlier_counts = outlier_counts
                st.session_state.stats_results  = None
                st.session_state.insights       = None
                st.session_state.pdf_bytes      = None
                st.session_state.ml_results     = None
                st.session_state.ml_engine      = MLEngine()

        with col2:
            st.markdown("#### After Preprocessing")
            if st.session_state.cleaned_df is not None:
                st.metric("Missing Values", "0")
                st.metric("Duplicate Rows", "0")
                st.metric("Total Rows",     f"{len(st.session_state.cleaned_df):,}")

        if st.session_state.cleaning_log:
            st.markdown("---")
            st.markdown("### Preprocessing Activity Log")
            for log in st.session_state.cleaning_log:
                st.markdown(f"""
                <div style="background:white;padding:15px;border-radius:8px;
                    border-left:4px solid #1E8449;margin:10px 0;">
                    <strong style="color:#1E8449;">✓</strong> {log['detail']}
                </div>
                """, unsafe_allow_html=True)

        if st.session_state.outlier_counts:
            st.markdown("---")
            st.markdown("### Outlier Detection Results")
            outlier_data = (
                pd.DataFrame({
                    'Column':   list(st.session_state.outlier_counts.keys()),
                    'Outliers': list(st.session_state.outlier_counts.values())
                }).sort_values('Outliers', ascending=False)
            )
            if not outlier_data.empty:
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.barh(outlier_data['Column'], outlier_data['Outliers'], color='#34D399')
                ax.set_xlabel('Number of Outliers')
                st.pyplot(fig)
                plt.close(fig)

        if st.session_state.cleaned_df is not None:
            st.markdown("---")
            if has_pro():
                st.download_button(
                    label="📥 Download Cleaned CSV",
                    data=seal.csv_bytes(st.session_state.cleaned_df),
                    file_name="cleaned_data.csv",
                    mime="text/csv"
                )
            else:
                upgrade_card("Cleaned CSV download")
    else:
        st.info("Please upload data in Data → Upload & Overview first.")
