"""Explore → AI Insights: plain-language findings from the results."""
import html as _html

import pandas as pd
import streamlit as st



def render(settings) -> None:
    insights_gen = st.session_state.insights_gen
    st.markdown("### 💡 What Your Data Is Telling You")

    if st.session_state.cleaned_df is not None and st.session_state.stats_results is not None:
        df           = st.session_state.cleaned_df
        stats_results = st.session_state.stats_results
        overview     = st.session_state.overview

        if st.button("🤖 Generate AI Insights", key="insights_btn"):
            with st.spinner("Generating insights..."):
                vif_df   = stats_results.get('vif', pd.DataFrame())
                insights = insights_gen.generate(df, stats_results, vif_df, overview)
                st.session_state.insights = insights

        if st.session_state.insights is not None:
            insights = st.session_state.insights

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"""
                <div style="background:white;padding:20px;border-radius:12px;
                    border:2px solid #1E8449;height:100%;">
                    <h4 style="color:#1E8449;">✅ Data Quality</h4>
                    <p><strong>Score:</strong> {overview['quality_score']:.0f}/100</p>
                    <p><strong>Complete:</strong> {100 - overview['missing_percentage']:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                highlights = '<br>'.join([f"• {_html.escape(str(h))}" for h in insights.get('highlights', [])[:3]])
                st.markdown(f"""
                <div style="background:white;padding:20px;border-radius:12px;
                    border:2px solid #F0A500;height:100%;">
                    <h4 style="color:#F0A500;">🔍 Key Findings</h4>
                    <p>{highlights or 'None'}</p>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                warn_items = '<br>'.join([f"• {_html.escape(str(w))}" for w in insights.get('warnings', [])[:3]])
                st.markdown(f"""
                <div style="background:white;padding:20px;border-radius:12px;
                    border:2px solid #C0392B;height:100%;">
                    <h4 style="color:#C0392B;">⚠️ Warnings</h4>
                    <p>{warn_items or 'None'}</p>
                </div>
                """, unsafe_allow_html=True)

            if insights.get('summary'):
                st.markdown("---")
                st.markdown("#### 📋 Summary")
                for s in insights['summary']:
                    st.markdown(f"- {s}")

            readiness = insights.get('readiness_score', 0)
            r_color   = ('#1E8449' if readiness >= 70 else
                         '#F0A500'  if readiness >= 40 else '#C0392B')
            st.markdown(f"""
            <div style="text-align:center;padding:30px;">
                <h3>Readiness Score</h3>
                <div style="width:150px;height:150px;border-radius:50%;
                    background:conic-gradient({r_color} {readiness}%, #E0E6ED {readiness}%);
                    display:inline-flex;align-items:center;justify-content:center;margin:20px;">
                    <div style="width:120px;height:120px;border-radius:50%;background:white;
                        display:flex;align-items:center;justify-content:center;
                        font-size:36px;font-weight:800;color:{r_color};
                        font-family:'JetBrains Mono',monospace;">{readiness:.0f}%</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if insights.get('recommendation'):
                st.markdown(f"""
                <div style="background:linear-gradient(135deg,#0A2342,#1B4F72);color:white;
                    padding:20px;border-radius:12px;margin-top:20px;">
                    <h4 style="color:#34D399;">💡 Recommendation</h4>
                    <p>{_html.escape(str(insights['recommendation']))}</p>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("Complete preprocessing and statistical tests first.")
