"""Report → PDF Report: build the PDF report and the Excel export."""
import io
import time
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from modules import seal
from views.pro import has_pro, upgrade_card


def render(settings) -> None:
    visualizer = st.session_state.visualizer
    pdf_gen = st.session_state.pdf_gen
    st.markdown("### 📄 Generate Professional PDF Report")

    if st.session_state.cleaned_df is not None and st.session_state.stats_results is not None:
        st.markdown("""
        <div style="background:white;padding:24px;border-radius:12px;
            border-left:4px solid #F0A500;margin-bottom:20px;">
            <h4 style="color:#0A2342;">Your Report Will Include:</h4>
            <p>✓ Executive Summary with Key Metrics</p>
            <p>✓ Complete Data Overview</p>
            <p>✓ All Statistical Tests</p>
            <p>✓ All Visualizations</p>
            <p>✓ AI-Powered Insights &amp; Recommendations</p>
        </div>
        """, unsafe_allow_html=True)

        if not has_pro():
            upgrade_card("PDF report export")
        elif st.button("🚀 Generate My PDF Report", key="pdf_btn"):
            progress_bar = st.progress(0)
            status_text  = st.empty()
            figures      = []
            try:
                status_text.markdown("📊 **Compiling statistics...**")
                progress_bar.progress(20)
                time.sleep(0.3)

                status_text.markdown("🎨 **Rendering visualizations...**")
                progress_bar.progress(45)
                figure_fns = [
                    lambda: visualizer.histograms(st.session_state.cleaned_df),
                    lambda: visualizer.correlation_heatmap(st.session_state.cleaned_df),
                    lambda: visualizer.boxplots(st.session_state.cleaned_df),
                ]
                for fn in figure_fns:
                    try:
                        fig = fn()
                        if fig:
                            figures.append(fig)
                    except Exception as fig_err:
                        st.warning(f"A visualization could not be rendered: {fig_err}")
                time.sleep(0.3)

                status_text.markdown("📝 **Writing insights...**")
                progress_bar.progress(70)
                time.sleep(0.3)

                status_text.markdown("📄 **Building PDF...**")
                progress_bar.progress(85)
                pdf_buffer = pdf_gen.generate(
                    df=st.session_state.uploaded_df,
                    overview=st.session_state.overview,
                    stats_results=st.session_state.stats_results,
                    insights=st.session_state.insights or {},
                    figures=figures,
                    cleaned_df=st.session_state.cleaned_df
                )
                st.session_state.pdf_bytes = pdf_buffer.getvalue()
                progress_bar.progress(100)
                status_text.markdown("✅ **Report generated successfully!**")

            except Exception as e:
                st.error(f"Error generating PDF: {e}")
            finally:
                for fig in figures:
                    plt.close(fig)

        with st.expander("🔐 Verify a report seal"):
            st.caption("Every StatsPro PDF ends with an Integrity Seal: a SHA-256 fingerprint of the exact "
                       "cleaned data it was computed from. Upload a cleaned_data.csv and paste the fingerprint "
                       "from the report to check that they belong together.")
            _vf = st.file_uploader("cleaned_data.csv", type=["csv"], key="seal_file")
            _vh = st.text_input("Fingerprint from the report (64 hex characters, spaces are fine)", key="seal_hash")
            if _vf is not None and _vh.strip():
                if seal.verify(_vf.getvalue(), _vh):
                    st.success("✅ Match — this data is exactly what the report was computed from.")
                else:
                    st.error("❌ No match — the file differs from the one used for the report "
                             "(or the fingerprint was copied incorrectly).")

        if st.session_state.pdf_bytes is not None:
            st.markdown("---")
            st.success("🎉 Your report is ready!")
            col_dl1, col_dl2 = st.columns(2)

            with col_dl1:
                st.download_button(
                    label="📥 Download PDF Report",
                    data=st.session_state.pdf_bytes,
                    file_name=f"statspro_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    key="download_pdf"
                )

            with col_dl2:
                if st.session_state.cleaned_df is not None:
                    excel_buffer = io.BytesIO()
                    try:
                        with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                            st.session_state.cleaned_df.to_excel(
                                writer, index=False, sheet_name='Cleaned Data'
                            )
                            if st.session_state.stats_results:
                                for sheet_name, result_df in st.session_state.stats_results.items():
                                    if isinstance(result_df, pd.DataFrame) and not result_df.empty:
                                        safe_name = sheet_name[:31]
                                        result_df.to_excel(writer, index=False, sheet_name=safe_name)
                        excel_buffer.seek(0)
                        st.download_button(
                            label="📥 Download Excel Report",
                            data=excel_buffer,
                            file_name=f"statspro_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            key="download_excel"
                        )
                    except Exception as xl_err:
                        st.error(f"Excel export failed: {xl_err}")
    else:
        st.info("Please complete all previous steps to generate the PDF report.")
