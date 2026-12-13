"""Explore → Visualizations: the chart gallery."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st



def render(settings) -> None:
    visualizer = st.session_state.visualizer
    st.markdown("### 📈 Interactive Visualizations")

    if st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df

        with st.expander("📊 Distribution Analysis", expanded=True):
            st.markdown("**Histograms with KDE Overlay**")
            fig = visualizer.histograms(df)
            if fig: st.pyplot(fig); plt.close(fig)
            st.markdown("**Box Plots**")
            fig = visualizer.boxplots(df)
            if fig: st.pyplot(fig); plt.close(fig)

        with st.expander("🔗 Correlation Visualizations", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Pearson Heatmap**")
                fig = visualizer.correlation_heatmap(df, method='pearson')
                if fig: st.pyplot(fig); plt.close(fig)
            with col2:
                st.markdown("**Spearman Heatmap**")
                fig = visualizer.correlation_heatmap(df, method='spearman')
                if fig: st.pyplot(fig); plt.close(fig)
            st.markdown("**Pairplot**")
            fig = visualizer.pairplot(df)
            if fig: st.pyplot(fig); plt.close(fig)

        with st.expander("📐 Normality Assessment", expanded=False):
            fig = visualizer.qq_plots(df)
            if fig: st.pyplot(fig); plt.close(fig)

        sr = st.session_state.stats_results
        if sr and not sr.get('vif', pd.DataFrame()).empty:
            with st.expander("🏗️ Multicollinearity", expanded=False):
                fig = visualizer.vif_chart(sr['vif'])
                if fig: st.pyplot(fig); plt.close(fig)
    else:
        st.info("Please preprocess your data first.")
