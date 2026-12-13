"""Explore → EDA: column summaries, distributions, correlations and missing values."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from views.common import safe_dataframe


def render(settings) -> None:
    st.markdown("### 📊 Exploratory Data Analysis")
    st.markdown("*Column summaries · Distributions · Ranked correlations · Missing patterns*")

    if st.session_state.cleaned_df is not None:
        df = st.session_state.cleaned_df

        st.markdown("#### 📋 Column Summary")
        summary_data = []
        for col in df.columns:
            col_data = df[col]
            missing     = col_data.isna().sum()
            missing_pct = (missing / len(df)) * 100
            unique      = col_data.nunique()
            dtype       = str(col_data.dtype)

            if pd.api.types.is_numeric_dtype(col_data) and not pd.api.types.is_bool_dtype(col_data):
                summary_data.append({
                    'Column':    col,
                    'Type':      dtype,
                    'Unique':    unique,
                    'Missing':   missing,
                    'Missing %': f"{missing_pct:.1f}%",
                    'Mean':      round(col_data.mean(), 2),
                    'Median':    round(col_data.median(), 2),
                    'Std':       round(col_data.std(), 2),
                    'Min':       round(col_data.min(), 2),
                    'Max':       round(col_data.max(), 2),
                    'Skewness':  round(col_data.skew(), 2),
                })
            else:
                top_val  = str(col_data.mode().iloc[0]) if not col_data.mode().empty else 'N/A'
                top_freq = int(col_data.value_counts().iloc[0]) if len(col_data.value_counts()) > 0 else 0
                summary_data.append({
                    'Column':    col,
                    'Type':      dtype,
                    'Unique':    unique,
                    'Missing':   missing,
                    'Missing %': f"{missing_pct:.1f}%",
                    'Top Value': top_val,
                    'Top Freq':  top_freq,
                })

        _sd = pd.DataFrame(summary_data)
        if "Top Freq" in _sd:
            _sd["Top Freq"] = pd.to_numeric(_sd["Top Freq"], errors="coerce").astype("Int64")
        safe_dataframe(_sd.astype(object).where(_sd.notna(), "–"), width="stretch", hide_index=True)
        st.markdown("---")

        st.markdown("#### 📈 Numeric Column Distributions")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            cols_per_row = 3
            for i in range(0, len(numeric_cols), cols_per_row):
                batch    = numeric_cols[i:i + cols_per_row]
                fig_cols = st.columns(len(batch))
                for j, col in enumerate(batch):
                    with fig_cols[j]:
                        fig, ax = plt.subplots(figsize=(4, 3))
                        ax.hist(df[col].dropna(), bins=30, color='#34D399',
                                edgecolor='#111', alpha=0.8)
                        ax.set_title(col, fontsize=10, fontweight='bold', color='#444')
                        ax.set_ylabel('Count')
                        st.pyplot(fig)
                        plt.close(fig)
        else:
            st.info("No numeric columns found.")

        st.markdown("---")

        st.markdown("#### 📊 Categorical Column Distributions")
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if cat_cols:
            cols_per_row = 3
            for i in range(0, len(cat_cols), cols_per_row):
                batch    = cat_cols[i:i + cols_per_row]
                fig_cols = st.columns(len(batch))
                for j, col in enumerate(batch):
                    with fig_cols[j]:
                        vc = df[col].value_counts()
                        if len(vc) > 1 and vc.iloc[0] == 1:
                            st.markdown(f"**{col}**")
                            st.caption(f"{len(vc):,} distinct values, none repeated: this looks like an "
                                       "ID or free-text column, so a frequency chart would not be informative.")
                            continue
                        top_n = vc.nlargest(10)
                        labels = [" ".join(str(v).split())[:22] + ("…" if len(" ".join(str(v).split())) > 22 else "")
                                  for v in top_n.index]
                        fig, ax = plt.subplots(figsize=(4, 3))
                        ax.barh(labels[::-1], top_n.values[::-1],
                                color='#34D399', edgecolor='#111')
                        ax.tick_params(axis='y', labelsize=8)
                        ax.set_title(col, fontsize=10, fontweight='bold', color='#444')
                        ax.set_xlabel('Count')
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
        else:
            st.info("No categorical columns found.")

        st.markdown("---")

        st.markdown("#### 🔗 Top Correlations (Ranked)")
        if len(numeric_cols) >= 2:
            corr_matrix = df[numeric_cols].corr()
            corr_pairs  = (
                corr_matrix
                .where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
                .stack()
                .reset_index()
            )
            corr_pairs.columns = ['Feature A', 'Feature B', 'Pearson r']
            corr_pairs['Abs r'] = corr_pairs['Pearson r'].abs()
            corr_pairs = corr_pairs.sort_values('Abs r', ascending=False).drop(columns='Abs r')
            corr_pairs['Pearson r'] = corr_pairs['Pearson r'].round(4)

            def _color_corr(val):
                try:
                    v = abs(float(val))
                except (TypeError, ValueError):
                    return ''
                if v >= 0.7:  return 'background-color: #D5F5E3; color: #1E8449; font-weight:700'
                if v >= 0.4:  return 'background-color: #FFF3CD; color: #F0A500; font-weight:600'
                return 'color: #6C757D'

            safe_dataframe(
                corr_pairs.style.map(_color_corr, subset=['Pearson r']),
                width="stretch"
            )
        else:
            st.info("Need at least 2 numeric columns for correlation analysis.")

        st.markdown("---")

        st.markdown("#### 🗺️ Missing Value Pattern")
        if df.isnull().sum().sum() > 0:
            fig, ax = plt.subplots(figsize=(12, max(4, len(df.columns) * 0.3)))
            sns.heatmap(df.isnull(), yticklabels=False, cbar=True,
                        cmap='RdYlGn_r', ax=ax)
            ax.set_title('Missing Value Matrix (Yellow = Missing)',
                         fontweight='bold', fontsize=12)
            ax.set_xlabel('Column')
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.success("✅ No missing values in the dataset.")

    else:
        st.info("Please preprocess your data in Data → Preprocessing first.")
