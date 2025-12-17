import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt

# Page Configuration
st.set_page_config(
    page_title="Bank Personal Loan Analysis Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #424242;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<p class="main-header">🏦 Bank Personal Loan Analysis Dashboard</p>', unsafe_allow_html=True)

# Load Data
@st.cache_data
def load_data():
    """Load and preprocess the dataset"""
    try:
        # Try different possible file names
        possible_names = [
            'Bank_Personal_Loan_Modelling.csv',
            'bank_personal_loan.csv',
            'Bank Personal Loan Modelling.csv',
            'data.csv'
        ]
        
        df = None
        for name in possible_names:
            try:
                df = pd.read_csv(name)
                break
            except FileNotFoundError:
                continue
        
        if df is None:
            # Create sample data if file not found
            st.warning("CSV file not found. Using sample data for demonstration.")
            np.random.seed(42)
            n = 5000
            df = pd.DataFrame({
                'ID': range(1, n+1),
                'Age': np.random.randint(23, 67, n),
                'Experience': np.random.randint(0, 43, n),
                'Income': np.random.randint(8, 224, n),
                'ZIP Code': np.random.randint(90000, 96700, n),
                'Family': np.random.randint(1, 5, n),
                'CCAvg': np.round(np.random.uniform(0, 10, n), 2),
                'Education': np.random.randint(1, 4, n),
                'Mortgage': np.random.choice([0] * 7 + list(range(0, 635)), n),
                'Personal Loan': np.random.choice([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], n),
                'Securities Account': np.random.choice([0, 1], n, p=[0.9, 0.1]),
                'CD Account': np.random.choice([0, 1], n, p=[0.94, 0.06]),
                'Online': np.random.choice([0, 1], n, p=[0.4, 0.6]),
                'CreditCard': np.random.choice([0, 1], n, p=[0.7, 0.3])
            })
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

# Load the data
df = load_data()

if df is not None:
    # Standardize column names
    df.columns = df.columns.str.strip()
    
    # Sidebar
    st.sidebar.title("📊 Dashboard Controls")
    st.sidebar.markdown("---")
    
    # Dataset Info
    st.sidebar.subheader("📋 Dataset Information")
    st.sidebar.write(f"**Total Records:** {len(df):,}")
    st.sidebar.write(f"**Total Features:** {len(df.columns)}")
    
    # Personal Loan Statistics
    loan_yes = df['Personal Loan'].sum()
    loan_no = len(df) - loan_yes
    st.sidebar.write(f"**Accepted Loan:** {loan_yes:,} ({loan_yes/len(df)*100:.1f}%)")
    st.sidebar.write(f"**Rejected Loan:** {loan_no:,} ({loan_no/len(df)*100:.1f}%)")
    
    st.sidebar.markdown("---")
    
    # Visualization Selection
    st.sidebar.subheader("🎯 Select Visualization")
    viz_options = [
        "📊 All Visualizations",
        "1️⃣ Income & Age Distribution (Histogram)",
        "2️⃣ CCAvg vs Income (Scatter Plot)",
        "3️⃣ Zipcode vs Income vs Personal Loan",
        "4️⃣ Correlation Heatmap",
        "5️⃣ Family Size vs Income vs Mortgage/CCAvg",
        "6️⃣ Securities vs CD vs Credit Cards",
        "7️⃣ Box & Whiskers Plot",
        "8️⃣ Education vs Income vs Personal Loan",
        "9️⃣ Mortgage vs Income vs Family vs Personal Loan"
    ]
    
    selected_viz = st.sidebar.selectbox("Choose visualization:", viz_options)
    
    # Color scheme
    color_scheme = st.sidebar.selectbox(
        "Color Scheme:",
        ["Default", "Viridis", "Plasma", "Blues", "Reds"]
    )
    
    # Map Personal Loan to labels
    df['Loan_Status'] = df['Personal Loan'].map({0: 'Not Accepted', 1: 'Accepted'})
    
    # Color mapping
    loan_colors = {'Not Accepted': '#EF553B', 'Accepted': '#00CC96'}
    loan_colors_numeric = {0: '#EF553B', 1: '#00CC96'}
    
    # Display Data Preview
    with st.expander("📋 View Raw Data"):
        st.dataframe(df.head(100), use_container_width=True)
    
    st.markdown("---")
    
    # ============================================
    # VISUALIZATION 1: Histogram for Income and Age Distribution
    # ============================================
    def plot_histogram():
        st.markdown('<p class="sub-header">1️⃣ Income & Age Distribution by Personal Loan Status</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Income Distribution
            fig_income = px.histogram(
                df, 
                x='Income', 
                color='Loan_Status',
                barmode='overlay',
                nbins=50,
                color_discrete_map=loan_colors,
                title='Income Distribution by Personal Loan Status',
                labels={'Income': 'Income (in $1000s)', 'count': 'Count', 'Loan_Status': 'Personal Loan'}
            )
            fig_income.update_layout(
                xaxis_title="Income (in $1000s)",
                yaxis_title="Count",
                legend_title="Personal Loan",
                height=450
            )
            fig_income.update_traces(opacity=0.7)
            st.plotly_chart(fig_income, use_container_width=True)
        
        with col2:
            # Age Distribution
            fig_age = px.histogram(
                df, 
                x='Age', 
                color='Loan_Status',
                barmode='overlay',
                nbins=40,
                color_discrete_map=loan_colors,
                title='Age Distribution by Personal Loan Status',
                labels={'Age': 'Age (Years)', 'count': 'Count', 'Loan_Status': 'Personal Loan'}
            )
            fig_age.update_layout(
                xaxis_title="Age (Years)",
                yaxis_title="Count",
                legend_title="Personal Loan",
                height=450
            )
            fig_age.update_traces(opacity=0.7)
            st.plotly_chart(fig_age, use_container_width=True)
        
        # Statistics
        st.markdown("**📈 Key Statistics:**")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Avg Income (Accepted)", f"${df[df['Personal Loan']==1]['Income'].mean():.1f}K")
        with col2:
            st.metric("Avg Income (Not Accepted)", f"${df[df['Personal Loan']==0]['Income'].mean():.1f}K")
        with col3:
            st.metric("Avg Age (Accepted)", f"{df[df['Personal Loan']==1]['Age'].mean():.1f} yrs")
        with col4:
            st.metric("Avg Age (Not Accepted)", f"{df[df['Personal Loan']==0]['Age'].mean():.1f} yrs")
    
    # ============================================
    # VISUALIZATION 2: Scatter Plot CCAvg vs Income
    # ============================================
    def plot_scatter_ccavg_income():
        st.markdown('<p class="sub-header">2️⃣ Credit Card Average Spending vs Income (by Personal Loan)</p>', unsafe_allow_html=True)
        
        fig = px.scatter(
            df,
            x='Income',
            y='CCAvg',
            color='Loan_Status',
            color_discrete_map=loan_colors,
            title='CCAvg vs Income with Personal Loan Status',
            labels={
                'Income': 'Annual Income (in $1000s)',
                'CCAvg': 'Credit Card Avg Spending (in $1000s)',
                'Loan_Status': 'Personal Loan'
            },
            opacity=0.6,
            hover_data=['Age', 'Family', 'Education']
        )
        fig.update_layout(
            height=550,
            xaxis_title="Annual Income (in $1000s)",
            yaxis_title="Credit Card Avg Spending (in $1000s)"
        )
        fig.update_traces(marker=dict(size=8))
        st.plotly_chart(fig, use_container_width=True)
        
        # Correlation info
        corr_accepted = df[df['Personal Loan']==1][['Income', 'CCAvg']].corr().iloc[0,1]
        corr_not_accepted = df[df['Personal Loan']==0][['Income', 'CCAvg']].corr().iloc[0,1]
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"📊 Correlation (Loan Accepted): **{corr_accepted:.3f}**")
        with col2:
            st.info(f"📊 Correlation (Loan Not Accepted): **{corr_not_accepted:.3f}**")
    
    # ============================================
    # VISUALIZATION 3: Zipcode vs Income vs Personal Loan
    # ============================================
    def plot_zipcode_income():
        st.markdown('<p class="sub-header">3️⃣ Zipcode vs Income vs Personal Loan</p>', unsafe_allow_html=True)
        
        # Create ZIP code regions
        df['ZIP_Region'] = pd.cut(df['ZIP Code'], bins=10, labels=[f'Region {i+1}' for i in range(10)])
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Scatter plot
            fig_scatter = px.scatter(
                df,
                x='ZIP Code',
                y='Income',
                color='Loan_Status',
                color_discrete_map=loan_colors,
                title='ZIP Code vs Income by Loan Status',
                opacity=0.5,
                labels={'ZIP Code': 'ZIP Code', 'Income': 'Income ($1000s)', 'Loan_Status': 'Personal Loan'}
            )
            fig_scatter.update_layout(height=450)
            st.plotly_chart(fig_scatter, use_container_width=True)
        
        with col2:
            # Average income by ZIP region
            zip_income = df.groupby(['ZIP_Region', 'Loan_Status'])['Income'].mean().reset_index()
            fig_bar = px.bar(
                zip_income,
                x='ZIP_Region',
                y='Income',
                color='Loan_Status',
                barmode='group',
                color_discrete_map=loan_colors,
                title='Average Income by ZIP Region & Loan Status',
                labels={'ZIP_Region': 'ZIP Region', 'Income': 'Avg Income ($1000s)', 'Loan_Status': 'Personal Loan'}
            )
            fig_bar.update_layout(height=450)
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Loan acceptance rate by ZIP region
        zip_loan = df.groupby('ZIP_Region')['Personal Loan'].mean().reset_index()
        zip_loan['Acceptance_Rate'] = zip_loan['Personal Loan'] * 100
        
        fig_rate = px.bar(
            zip_loan,
            x='ZIP_Region',
            y='Acceptance_Rate',
            title='Loan Acceptance Rate by ZIP Region',
            labels={'ZIP_Region': 'ZIP Region', 'Acceptance_Rate': 'Acceptance Rate (%)'},
            color='Acceptance_Rate',
            color_continuous_scale='Blues'
        )
        fig_rate.update_layout(height=400)
        st.plotly_chart(fig_rate, use_container_width=True)
    
    # ============================================
    # VISUALIZATION 4: Correlation Heatmap
    # ============================================
    def plot_correlation_heatmap():
        st.markdown('<p class="sub-header">4️⃣ Correlation Heatmap - All Columns</p>', unsafe_allow_html=True)
        
        # Select numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # Remove ID if present
        numeric_cols = [col for col in numeric_cols if col.upper() != 'ID']
        
        # Calculate correlation matrix
        corr_matrix = df[numeric_cols].corr()
        
        # Create heatmap using plotly
        fig = px.imshow(
            corr_matrix,
            labels=dict(color="Correlation"),
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            color_continuous_scale='RdBu_r',
            aspect='auto',
            title='Correlation Heatmap of All Numeric Features'
        )
        
        # Add correlation values as text
        fig.update_traces(
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            textfont={"size": 10}
        )
        
        fig.update_layout(
            height=700,
            width=900,
            xaxis_title="Features",
            yaxis_title="Features"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Top correlations with Personal Loan
        st.markdown("**🎯 Top Correlations with Personal Loan:**")
        loan_corr = corr_matrix['Personal Loan'].drop('Personal Loan').sort_values(key=abs, ascending=False)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Positive Correlations:**")
            pos_corr = loan_corr[loan_corr > 0].head(5)
            for feat, val in pos_corr.items():
                st.write(f"• {feat}: **{val:.3f}**")
        with col2:
            st.markdown("**Negative Correlations:**")
            neg_corr = loan_corr[loan_corr < 0].head(5)
            for feat, val in neg_corr.items():
                st.write(f"• {feat}: **{val:.3f}**")
    
    # ============================================
    # VISUALIZATION 5: Family Size vs Income vs Mortgage/CCAvg
    # ============================================
    def plot_family_income_mortgage():
        st.markdown('<p class="sub-header">5️⃣ Family Size vs Income vs Mortgage/CCAvg vs Personal Loan</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Family Size vs Income vs Mortgage
            fig1 = px.scatter(
                df,
                x='Income',
                y='Mortgage',
                color='Loan_Status',
                size='Family',
                color_discrete_map=loan_colors,
                title='Family Size vs Income vs Mortgage by Loan Status',
                labels={
                    'Income': 'Income ($1000s)',
                    'Mortgage': 'Mortgage ($1000s)',
                    'Family': 'Family Size',
                    'Loan_Status': 'Personal Loan'
                },
                hover_data=['Age', 'CCAvg']
            )
            fig1.update_layout(height=500)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Family Size vs Income vs CCAvg
            fig2 = px.scatter(
                df,
                x='Income',
                y='CCAvg',
                color='Loan_Status',
                size='Family',
                color_discrete_map=loan_colors,
                title='Family Size vs Income vs CCAvg by Loan Status',
                labels={
                    'Income': 'Income ($1000s)',
                    'CCAvg': 'CC Avg Spending ($1000s)',
                    'Family': 'Family Size',
                    'Loan_Status': 'Personal Loan'
                },
                hover_data=['Age', 'Mortgage']
            )
            fig2.update_layout(height=500)
            st.plotly_chart(fig2, use_container_width=True)
        
        # Summary statistics by family size
        family_stats = df.groupby(['Family', 'Personal Loan']).agg({
            'Income': 'mean',
            'Mortgage': 'mean',
            'CCAvg': 'mean'
        }).round(2).reset_index()
        family_stats['Loan_Status'] = family_stats['Personal Loan'].map({0: 'Not Accepted', 1: 'Accepted'})
        
        fig3 = px.bar(
            family_stats,
            x='Family',
            y='Income',
            color='Loan_Status',
            barmode='group',
            color_discrete_map=loan_colors,
            title='Average Income by Family Size and Loan Status',
            labels={'Family': 'Family Size', 'Income': 'Avg Income ($1000s)', 'Loan_Status': 'Personal Loan'}
        )
        fig3.update_layout(height=400)
        st.plotly_chart(fig3, use_container_width=True)
    
    # ============================================
    # VISUALIZATION 6: Securities vs CD vs Credit Cards
    # ============================================
    def plot_securities_cd_cc():
        st.markdown('<p class="sub-header">6️⃣ Securities Account vs CD Account vs Credit Card vs Personal Loan</p>', unsafe_allow_html=True)
        
        # Create cross-tabulation data
        features = ['Securities Account', 'CD Account', 'CreditCard']
        
        col1, col2, col3 = st.columns(3)
        
        for idx, (col, feature) in enumerate(zip([col1, col2, col3], features)):
            with col:
                cross_tab = pd.crosstab(df[feature], df['Personal Loan'])
                cross_tab_pct = cross_tab.div(cross_tab.sum(axis=1), axis=0) * 100
                
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    name='Not Accepted',
                    x=['No ' + feature.split()[0], 'Has ' + feature.split()[0]],
                    y=cross_tab_pct[0],
                    marker_color='#EF553B'
                ))
                fig.add_trace(go.Bar(
                    name='Accepted',
                    x=['No ' + feature.split()[0], 'Has ' + feature.split()[0]],
                    y=cross_tab_pct[1],
                    marker_color='#00CC96'
                ))
                fig.update_layout(
                    barmode='stack',
                    title=f'{feature} vs Loan',
                    yaxis_title='Percentage (%)',
                    height=400,
                    showlegend=True
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Combined 3D visualization
        st.markdown("**🔍 Combined Analysis:**")
        
        # Group data
        combined = df.groupby(['Securities Account', 'CD Account', 'CreditCard', 'Personal Loan']).size().reset_index(name='Count')
        combined['Securities'] = combined['Securities Account'].map({0: 'No Securities', 1: 'Has Securities'})
        combined['CD'] = combined['CD Account'].map({0: 'No CD', 1: 'Has CD'})
        combined['CC'] = combined['CreditCard'].map({0: 'No Credit Card', 1: 'Has Credit Card'})
        combined['Loan'] = combined['Personal Loan'].map({0: 'Not Accepted', 1: 'Accepted'})
        
        fig_sunburst = px.sunburst(
            combined,
            path=['Securities', 'CD', 'CC', 'Loan'],
            values='Count',
            title='Hierarchical View: Securities → CD Account → Credit Card → Personal Loan',
            color='Count',
            color_continuous_scale='Blues'
        )
        fig_sunburst.update_layout(height=600)
        st.plotly_chart(fig_sunburst, use_container_width=True)
    
    # ============================================
    # VISUALIZATION 7: Box and Whiskers Plot
    # ============================================
    def plot_box_whiskers():
        st.markdown('<p class="sub-header">7️⃣ Box and Whiskers Plot - Credit Card, CCAvg, and Income</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # CCAvg by Personal Loan and Credit Card ownership
            fig1 = px.box(
                df,
                x='CreditCard',
                y='CCAvg',
                color='Loan_Status',
                color_discrete_map=loan_colors,
                title='CCAvg Distribution by Credit Card Ownership & Loan Status',
                labels={
                    'CreditCard': 'Has Credit Card (0=No, 1=Yes)',
                    'CCAvg': 'CC Avg Spending ($1000s)',
                    'Loan_Status': 'Personal Loan'
                }
            )
            fig1.update_layout(height=450)
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Income by Personal Loan and Credit Card ownership
            fig2 = px.box(
                df,
                x='CreditCard',
                y='Income',
                color='Loan_Status',
                color_discrete_map=loan_colors,
                title='Income Distribution by Credit Card Ownership & Loan Status',
                labels={
                    'CreditCard': 'Has Credit Card (0=No, 1=Yes)',
                    'Income': 'Income ($1000s)',
                    'Loan_Status': 'Personal Loan'
                }
            )
            fig2.update_layout(height=450)
            st.plotly_chart(fig2, use_container_width=True)
        
        # Combined box plot for all metrics
        st.markdown("**📊 Overall Distribution by Personal Loan Status:**")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            fig_income = px.box(
                df,
                x='Loan_Status',
                y='Income',
                color='Loan_Status',
                color_discrete_map=loan_colors,
                title='Income Distribution',
                labels={'Loan_Status': 'Personal Loan', 'Income': 'Income ($1000s)'}
            )
            fig_income.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_income, use_container_width=True)
        
        with col2:
            fig_ccavg = px.box(
                df,
                x='Loan_Status',
                y='CCAvg',
                color='Loan_Status',
                color_discrete_map=loan_colors,
                title='CCAvg Distribution',
                labels={'Loan_Status': 'Personal Loan', 'CCAvg': 'CCAvg ($1000s)'}
            )
            fig_ccavg.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_ccavg, use_container_width=True)
        
        with col3:
            fig_mortgage = px.box(
                df,
                x='Loan_Status',
                y='Mortgage',
                color='Loan_Status',
                color_discrete_map=loan_colors,
                title='Mortgage Distribution',
                labels={'Loan_Status': 'Personal Loan', 'Mortgage': 'Mortgage ($1000s)'}
            )
            fig_mortgage.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_mortgage, use_container_width=True)
        
        # Violin plots for more detail
        st.markdown("**🎻 Violin Plots (Detailed Distribution):**")
        fig_violin = make_subplots(rows=1, cols=3, subplot_titles=['Income', 'CCAvg', 'Mortgage'])
        
        for i, col_name in enumerate(['Income', 'CCAvg', 'Mortgage'], 1):
            for loan_status, color in zip([0, 1], ['#EF553B', '#00CC96']):
                fig_violin.add_trace(
                    go.Violin(
                        y=df[df['Personal Loan']==loan_status][col_name],
                        name=f"{'Accepted' if loan_status else 'Not Accepted'}",
                        box_visible=True,
                        meanline_visible=True,
                        fillcolor=color,
                        line_color=color,
                        opacity=0.6,
                        showlegend=(i==1)
                    ),
                    row=1, col=i
                )
        
        fig_violin.update_layout(height=450, title_text="Distribution Comparison")
        st.plotly_chart(fig_violin, use_container_width=True)
    
    # ============================================
    # VISUALIZATION 8: Education vs Income vs Personal Loan
    # ============================================
    def plot_education_income():
        st.markdown('<p class="sub-header">8️⃣ Education vs Income vs Personal Loan</p>', unsafe_allow_html=True)
        
        # Map education levels
        edu_map = {1: 'Undergrad', 2: 'Graduate', 3: 'Advanced/Professional'}
        df['Education_Level'] = df['Education'].map(edu_map)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Box plot
            fig_box = px.box(
                df,
                x='Education_Level',
                y='Income',
                color='Loan_Status',
                color_discrete_map=loan_colors,
                title='Income Distribution by Education & Loan Status',
                labels={
                    'Education_Level': 'Education Level',
                    'Income': 'Income ($1000s)',
                    'Loan_Status': 'Personal Loan'
                },
                category_orders={'Education_Level': ['Undergrad', 'Graduate', 'Advanced/Professional']}
            )
            fig_box.update_layout(height=500)
            st.plotly_chart(fig_box, use_container_width=True)
        
        with col2:
            # Loan acceptance rate by education
            edu_loan = df.groupby('Education_Level').agg({
                'Personal Loan': ['sum', 'count', 'mean'],
                'Income': 'mean'
            }).reset_index()
            edu_loan.columns = ['Education_Level', 'Accepted', 'Total', 'Acceptance_Rate', 'Avg_Income']
            edu_loan['Acceptance_Rate'] = edu_loan['Acceptance_Rate'] * 100
            
            fig_rate = px.bar(
                edu_loan,
                x='Education_Level',
                y='Acceptance_Rate',
                color='Avg_Income',
                title='Loan Acceptance Rate by Education Level',
                labels={
                    'Education_Level': 'Education Level',
                    'Acceptance_Rate': 'Acceptance Rate (%)',
                    'Avg_Income': 'Avg Income'
                },
                text='Acceptance_Rate',
                category_orders={'Education_Level': ['Undergrad', 'Graduate', 'Advanced/Professional']},
                color_continuous_scale='Viridis'
            )
            fig_rate.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig_rate.update_layout(height=500)
            st.plotly_chart(fig_rate, use_container_width=True)
        
        # Scatter plot
        fig_scatter = px.scatter(
            df,
            x='Education',
            y='Income',
            color='Loan_Status',
            color_discrete_map=loan_colors,
            title='Education vs Income Scatter Plot',
            labels={
                'Education': 'Education Level (1=Undergrad, 2=Graduate, 3=Advanced)',
                'Income': 'Income ($1000s)',
                'Loan_Status': 'Personal Loan'
            },
            hover_data=['Age', 'Family', 'CCAvg']
        )
        fig_scatter.update_layout(height=450)
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Summary metrics
        st.markdown("**📊 Summary Statistics by Education Level:**")
        summary = df.groupby('Education_Level').agg({
            'Income': ['mean', 'median', 'std'],
            'Personal Loan': 'mean',
            'CCAvg': 'mean'
        }).round(2)
        summary.columns = ['Avg Income', 'Median Income', 'Std Dev', 'Loan Accept Rate', 'Avg CCAvg']
        summary['Loan Accept Rate'] = (summary['Loan Accept Rate'] * 100).round(1).astype(str) + '%'
        st.dataframe(summary, use_container_width=True)
    
    # ============================================
    # VISUALIZATION 9: Mortgage vs Income vs Family vs Personal Loan
    # ============================================
    def plot_mortgage_income_family():
        st.markdown('<p class="sub-header">9️⃣ Mortgage vs Income vs Family Size vs Personal Loan</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # 3D Scatter plot
            fig_3d = px.scatter_3d(
                df,
                x='Income',
                y='Mortgage',
                z='Family',
                color='Loan_Status',
                color_discrete_map=loan_colors,
                title='3D: Income vs Mortgage vs Family Size',
                labels={
                    'Income': 'Income ($1000s)',
                    'Mortgage': 'Mortgage ($1000s)',
                    'Family': 'Family Size',
                    'Loan_Status': 'Personal Loan'
                },
                opacity=0.7
            )
            fig_3d.update_layout(height=550)
            st.plotly_chart(fig_3d, use_container_width=True)
        
        with col2:
            # Bubble chart
            fig_bubble = px.scatter(
                df,
                x='Income',
                y='Mortgage',
                size='Family',
                color='Loan_Status',
                color_discrete_map=loan_colors,
                title='Income vs Mortgage (Size = Family Size)',
                labels={
                    'Income': 'Income ($1000s)',
                    'Mortgage': 'Mortgage ($1000s)',
                    'Family': 'Family Size',
                    'Loan_Status': 'Personal Loan'
                },
                hover_data=['Age', 'Education', 'CCAvg']
            )
            fig_bubble.update_layout(height=550)
            st.plotly_chart(fig_bubble, use_container_width=True)
        
        # Faceted scatter plot by family size
        fig_facet = px.scatter(
            df,
            x='Income',
            y='Mortgage',
            color='Loan_Status',
            facet_col='Family',
            color_discrete_map=loan_colors,
            title='Income vs Mortgage by Family Size',
            labels={
                'Income': 'Income ($1000s)',
                'Mortgage': 'Mortgage ($1000s)',
                'Loan_Status': 'Personal Loan'
            },
            opacity=0.6
        )
        fig_facet.update_layout(height=400)
        st.plotly_chart(fig_facet, use_container_width=True)
        
        # Summary heatmap
        st.markdown("**📊 Average Mortgage by Family Size and Loan Status:**")
        pivot_data = df.pivot_table(
            values='Mortgage',
            index='Family',
            columns='Personal Loan',
            aggfunc='mean'
        ).round(2)
        pivot_data.columns = ['Not Accepted', 'Accepted']
        
        fig_heatmap = px.imshow(
            pivot_data,
            labels=dict(x="Personal Loan", y="Family Size", color="Avg Mortgage"),
            x=pivot_data.columns,
            y=pivot_data.index,
            color_continuous_scale='Blues',
            title='Average Mortgage Heatmap'
        )
        fig_heatmap.update_traces(
            text=pivot_data.values.round(1),
            texttemplate="%{text}",
            textfont={"size": 14}
        )
        fig_heatmap.update_layout(height=350)
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # ============================================
    # RENDER SELECTED VISUALIZATION
    # ============================================
    if selected_viz == "📊 All Visualizations":
        plot_histogram()
        st.markdown("---")
        plot_scatter_ccavg_income()
        st.markdown("---")
        plot_zipcode_income()
        st.markdown("---")
        plot_correlation_heatmap()
        st.markdown("---")
        plot_family_income_mortgage()
        st.markdown("---")
        plot_securities_cd_cc()
        st.markdown("---")
        plot_box_whiskers()
        st.markdown("---")
        plot_education_income()
        st.markdown("---")
        plot_mortgage_income_family()
    elif selected_viz == "1️⃣ Income & Age Distribution (Histogram)":
        plot_histogram()
    elif selected_viz == "2️⃣ CCAvg vs Income (Scatter Plot)":
        plot_scatter_ccavg_income()
    elif selected_viz == "3️⃣ Zipcode vs Income vs Personal Loan":
        plot_zipcode_income()
    elif selected_viz == "4️⃣ Correlation Heatmap":
        plot_correlation_heatmap()
    elif selected_viz == "5️⃣ Family Size vs Income vs Mortgage/CCAvg":
        plot_family_income_mortgage()
    elif selected_viz == "6️⃣ Securities vs CD vs Credit Cards":
        plot_securities_cd_cc()
    elif selected_viz == "7️⃣ Box & Whiskers Plot":
        plot_box_whiskers()
    elif selected_viz == "8️⃣ Education vs Income vs Personal Loan":
        plot_education_income()
    elif selected_viz == "9️⃣ Mortgage vs Income vs Family vs Personal Loan":
        plot_mortgage_income_family()
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #888;'>
            <p>📊 Bank Personal Loan Analysis Dashboard | Built with Streamlit & Plotly</p>
        </div>
    """, unsafe_allow_html=True)

else:
    st.error("Failed to load data. Please check if the CSV file exists.")