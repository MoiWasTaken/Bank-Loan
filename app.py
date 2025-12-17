import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page Configuration
st.set_page_config(
    page_title="Bank Personal Loan Analysis",
    page_icon="🏦",
    layout="wide"
)

# Title
st.title("🏦 Bank Personal Loan Analysis Dashboard")
st.markdown("---")

# ======================
# DATA LOADING SECTION
# ======================

# Option 1: File Upload
st.sidebar.header("📁 Data Upload")
uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=['csv'])

# Load data
df = None

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("✅ File uploaded successfully!")
else:
    # Option 2: Try to load from local file
    try:
        df = pd.read_csv('Bank_Personal_Loan_Modelling.csv')
        st.sidebar.success("✅ Loaded from local file")
    except FileNotFoundError:
        st.sidebar.warning("⚠️ Please upload a CSV file")

# ======================
# MAIN DASHBOARD
# ======================

if df is not None:
    # Clean column names
    df.columns = df.columns.str.strip()
    
    # Show data info
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Dataset Info")
    st.sidebar.write(f"Rows: {len(df)}")
    st.sidebar.write(f"Columns: {len(df.columns)}")
    
    # Check columns
    st.sidebar.markdown("**Columns:**")
    st.sidebar.write(list(df.columns))
    
    # Create Loan Status label
    if 'Personal Loan' in df.columns:
        df['Loan_Status'] = df['Personal Loan'].map({0: 'Not Accepted', 1: 'Accepted'})
    
    # Color scheme
    colors = {'Not Accepted': '#EF553B', 'Accepted': '#00CC96'}
    
    # Data Preview
    st.subheader("📋 Data Preview")
    st.dataframe(df.head(10), use_container_width=True)
    st.markdown("---")
    
    # ======================
    # VISUALIZATION 1: Histograms
    # ======================
    st.subheader("1️⃣ Income & Age Distribution by Personal Loan Status")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if 'Income' in df.columns:
            fig1 = px.histogram(
                df, x='Income', color='Loan_Status',
                barmode='overlay', nbins=50,
                color_discrete_map=colors,
                title='Income Distribution'
            )
            fig1.update_traces(opacity=0.7)
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.error("'Income' column not found")
    
    with col2:
        if 'Age' in df.columns:
            fig2 = px.histogram(
                df, x='Age', color='Loan_Status',
                barmode='overlay', nbins=40,
                color_discrete_map=colors,
                title='Age Distribution'
            )
            fig2.update_traces(opacity=0.7)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.error("'Age' column not found")
    
    st.markdown("---")
    
    # ======================
    # VISUALIZATION 2: Scatter Plot CCAvg vs Income
    # ======================
    st.subheader("2️⃣ CCAvg vs Income (Scatter Plot)")
    
    if 'CCAvg' in df.columns and 'Income' in df.columns:
        fig3 = px.scatter(
            df, x='Income', y='CCAvg', color='Loan_Status',
            color_discrete_map=colors,
            title='Credit Card Avg Spending vs Income',
            opacity=0.6
        )
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.error("Required columns not found")
    
    st.markdown("---")
    
    # ======================
    # VISUALIZATION 3: Zipcode vs Income
    # ======================
    st.subheader("3️⃣ Zipcode vs Income vs Personal Loan")
    
    zip_col = None
    for col in ['ZIP Code', 'ZIPCode', 'Zipcode', 'ZIP_Code', 'zipcode']:
        if col in df.columns:
            zip_col = col
            break
    
    if zip_col and 'Income' in df.columns:
        col1, col2 = st.columns(2)
        
        with col1:
            fig4 = px.scatter(
                df, x=zip_col, y='Income', color='Loan_Status',
                color_discrete_map=colors,
                title='ZIP Code vs Income',
                opacity=0.5
            )
            st.plotly_chart(fig4, use_container_width=True)
        
        with col2:
            # Create ZIP regions
            df['ZIP_Region'] = pd.qcut(df[zip_col], q=5, labels=['Region 1', 'Region 2', 'Region 3', 'Region 4', 'Region 5'])
            zip_stats = df.groupby(['ZIP_Region', 'Loan_Status'])['Income'].mean().reset_index()
            
            fig5 = px.bar(
                zip_stats, x='ZIP_Region', y='Income', color='Loan_Status',
                barmode='group', color_discrete_map=colors,
                title='Avg Income by ZIP Region'
            )
            st.plotly_chart(fig5, use_container_width=True)
    else:
        st.error(f"ZIP Code column not found. Available: {list(df.columns)}")
    
    st.markdown("---")
    
    # ======================
    # VISUALIZATION 4: Correlation Heatmap
    # ======================
    st.subheader("4️⃣ Correlation Heatmap - All Columns")
    
    # Get numeric columns only
    numeric_df = df.select_dtypes(include=[np.number])
    
    # Remove ID column if exists
    cols_to_drop = [col for col in numeric_df.columns if 'id' in col.lower()]
    numeric_df = numeric_df.drop(columns=cols_to_drop, errors='ignore')
    
    corr_matrix = numeric_df.corr()
    
    fig6 = px.imshow(
        corr_matrix,
        text_auto='.2f',
        color_continuous_scale='RdBu_r',
        title='Correlation Heatmap',
        aspect='auto'
    )
    fig6.update_layout(height=600)
    st.plotly_chart(fig6, use_container_width=True)
    
    st.markdown("---")
    
    # ======================
    # VISUALIZATION 5: Family Size vs Income vs Mortgage/CCAvg
    # ======================
    st.subheader("5️⃣ Family Size vs Income vs Mortgage/CCAvg vs Personal Loan")
    
    family_col = None
    for col in ['Family', 'family', 'Family Size']:
        if col in df.columns:
            family_col = col
            break
    
    if family_col and 'Income' in df.columns:
        col1, col2 = st.columns(2)
        
        with col1:
            if 'Mortgage' in df.columns:
                fig7 = px.scatter(
                    df, x='Income', y='Mortgage', color='Loan_Status',
                    size=family_col, color_discrete_map=colors,
                    title='Income vs Mortgage (Size=Family)',
                    hover_data=[family_col]
                )
                st.plotly_chart(fig7, use_container_width=True)
        
        with col2:
            if 'CCAvg' in df.columns:
                fig8 = px.scatter(
                    df, x='Income', y='CCAvg', color='Loan_Status',
                    size=family_col, color_discrete_map=colors,
                    title='Income vs CCAvg (Size=Family)',
                    hover_data=[family_col]
                )
                st.plotly_chart(fig8, use_container_width=True)
        
        # Bar chart by family size
        family_stats = df.groupby([family_col, 'Loan_Status'])['Income'].mean().reset_index()
        fig9 = px.bar(
            family_stats, x=family_col, y='Income', color='Loan_Status',
            barmode='group', color_discrete_map=colors,
            title='Avg Income by Family Size'
        )
        st.plotly_chart(fig9, use_container_width=True)
    
    st.markdown("---")
    
    # ======================
    # VISUALIZATION 6: Securities vs CD vs Credit Cards
    # ======================
    st.subheader("6️⃣ Securities vs CD Account vs Credit Cards vs Personal Loan")
    
    # Find columns
    sec_col = None
    cd_col = None
    cc_col = None
    
    for col in df.columns:
        if 'securities' in col.lower():
            sec_col = col
        if 'cd' in col.lower() and 'account' in col.lower():
            cd_col = col
        if 'creditcard' in col.lower() or col == 'CreditCard':
            cc_col = col
    
    if sec_col and cd_col and cc_col:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            sec_loan = df.groupby([sec_col, 'Personal Loan']).size().unstack(fill_value=0)
            sec_loan_pct = sec_loan.div(sec_loan.sum(axis=1), axis=0) * 100
            
            fig10 = go.Figure()
            fig10.add_trace(go.Bar(name='Not Accepted', x=['No', 'Yes'], y=sec_loan_pct[0], marker_color='#EF553B'))
            fig10.add_trace(go.Bar(name='Accepted', x=['No', 'Yes'], y=sec_loan_pct[1], marker_color='#00CC96'))
            fig10.update_layout(barmode='stack', title='Securities Account', yaxis_title='%')
            st.plotly_chart(fig10, use_container_width=True)
        
        with col2:
            cd_loan = df.groupby([cd_col, 'Personal Loan']).size().unstack(fill_value=0)
            cd_loan_pct = cd_loan.div(cd_loan.sum(axis=1), axis=0) * 100
            
            fig11 = go.Figure()
            fig11.add_trace(go.Bar(name='Not Accepted', x=['No', 'Yes'], y=cd_loan_pct[0], marker_color='#EF553B'))
            fig11.add_trace(go.Bar(name='Accepted', x=['No', 'Yes'], y=cd_loan_pct[1], marker_color='#00CC96'))
            fig11.update_layout(barmode='stack', title='CD Account', yaxis_title='%')
            st.plotly_chart(fig11, use_container_width=True)
        
        with col3:
            cc_loan = df.groupby([cc_col, 'Personal Loan']).size().unstack(fill_value=0)
            cc_loan_pct = cc_loan.div(cc_loan.sum(axis=1), axis=0) * 100
            
            fig12 = go.Figure()
            fig12.add_trace(go.Bar(name='Not Accepted', x=['No', 'Yes'], y=cc_loan_pct[0], marker_color='#EF553B'))
            fig12.add_trace(go.Bar(name='Accepted', x=['No', 'Yes'], y=cc_loan_pct[1], marker_color='#00CC96'))
            fig12.update_layout(barmode='stack', title='Credit Card', yaxis_title='%')
            st.plotly_chart(fig12, use_container_width=True)
    else:
        st.warning(f"Some columns not found. Found: Securities={sec_col}, CD={cd_col}, CreditCard={cc_col}")
    
    st.markdown("---")
    
    # ======================
    # VISUALIZATION 7: Box and Whiskers Plot
    # ======================
    st.subheader("7️⃣ Box and Whiskers Plot - Credit Card, CCAvg, Income")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if 'Income' in df.columns:
            fig13 = px.box(
                df, x='Loan_Status', y='Income', color='Loan_Status',
                color_discrete_map=colors, title='Income Distribution'
            )
            fig13.update_layout(showlegend=False)
            st.plotly_chart(fig13, use_container_width=True)
    
    with col2:
        if 'CCAvg' in df.columns:
            fig14 = px.box(
                df, x='Loan_Status', y='CCAvg', color='Loan_Status',
                color_discrete_map=colors, title='CCAvg Distribution'
            )
            fig14.update_layout(showlegend=False)
            st.plotly_chart(fig14, use_container_width=True)
    
    with col3:
        if 'Mortgage' in df.columns:
            fig15 = px.box(
                df, x='Loan_Status', y='Mortgage', color='Loan_Status',
                color_discrete_map=colors, title='Mortgage Distribution'
            )
            fig15.update_layout(showlegend=False)
            st.plotly_chart(fig15, use_container_width=True)
    
    # Additional: Box by Credit Card ownership
    if cc_col and 'CCAvg' in df.columns:
        fig16 = px.box(
            df, x=cc_col, y='CCAvg', color='Loan_Status',
            color_discrete_map=colors,
            title='CCAvg by Credit Card Ownership & Loan Status'
        )
        st.plotly_chart(fig16, use_container_width=True)
    
    st.markdown("---")
    
    # ======================
    # VISUALIZATION 8: Education vs Income vs Personal Loan
    # ======================
    st.subheader("8️⃣ Education vs Income vs Personal Loan")
    
    if 'Education' in df.columns and 'Income' in df.columns:
        # Map education
        edu_map = {1: 'Undergrad', 2: 'Graduate', 3: 'Advanced/Professional'}
        df['Education_Level'] = df['Education'].map(edu_map)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig17 = px.box(
                df, x='Education_Level', y='Income', color='Loan_Status',
                color_discrete_map=colors,
                title='Income by Education & Loan Status',
                category_orders={'Education_Level': ['Undergrad', 'Graduate', 'Advanced/Professional']}
            )
            st.plotly_chart(fig17, use_container_width=True)
        
        with col2:
            edu_stats = df.groupby('Education_Level')['Personal Loan'].mean().reset_index()
            edu_stats['Acceptance_Rate'] = edu_stats['Personal Loan'] * 100
            
            fig18 = px.bar(
                edu_stats, x='Education_Level', y='Acceptance_Rate',
                title='Loan Acceptance Rate by Education',
                text='Acceptance_Rate',
                category_orders={'Education_Level': ['Undergrad', 'Graduate', 'Advanced/Professional']}
            )
            fig18.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            st.plotly_chart(fig18, use_container_width=True)
    
    st.markdown("---")
    
    # ======================
    # VISUALIZATION 9: Mortgage vs Income vs Family vs Personal Loan
    # ======================
    st.subheader("9️⃣ Mortgage vs Income vs Family Size vs Personal Loan")
    
    if 'Mortgage' in df.columns and 'Income' in df.columns and family_col:
        col1, col2 = st.columns(2)
        
        with col1:
            fig19 = px.scatter_3d(
                df, x='Income', y='Mortgage', z=family_col,
                color='Loan_Status', color_discrete_map=colors,
                title='3D: Income vs Mortgage vs Family',
                opacity=0.7
            )
            fig19.update_layout(height=500)
            st.plotly_chart(fig19, use_container_width=True)
        
        with col2:
            fig20 = px.scatter(
                df, x='Income', y='Mortgage', color='Loan_Status',
                size=family_col, color_discrete_map=colors,
                title='Income vs Mortgage (Size=Family)',
                opacity=0.6
            )
            fig20.update_layout(height=500)
            st.plotly_chart(fig20, use_container_width=True)
        
        # Faceted by family size
        fig21 = px.scatter(
            df, x='Income', y='Mortgage', color='Loan_Status',
            facet_col=family_col, color_discrete_map=colors,
            title='Income vs Mortgage by Family Size',
            opacity=0.5
        )
        st.plotly_chart(fig21, use_container_width=True)
    
    # ======================
    # FOOTER
    # ======================
    st.markdown("---")
    st.markdown("📊 **Bank Personal Loan Analysis Dashboard** | Built with Streamlit & Plotly")

else:
    # No data loaded - show instructions
    st.warning("👆 Please upload your CSV file using the sidebar")
    
    st.markdown("""
    ### 📋 Expected CSV Columns:
    
    | Column | Description |
    |--------|-------------|
    | Age | Customer's age |
    | Income | Annual income ($1000s) |
    | Family | Family size |
    | CCAvg | Credit card average spending |
    | Education | Education level (1, 2, 3) |
    | Mortgage | Mortgage value |
    | Personal Loan | Target (0 or 1) |
    | Securities Account | Has securities account |
    | CD Account | Has CD account |
    | CreditCard | Has credit card |
    | ZIP Code | ZIP code |
    """)
    
    st.info("💡 Upload your `Bank_Personal_Loan_Modelling.csv` file to get started!")