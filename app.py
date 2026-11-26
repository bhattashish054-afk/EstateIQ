from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'data' / 'train.csv'

st.set_page_config(page_title='EstateIQ | House Price Intelligence', page_icon='🏠', layout='wide')
st.markdown('''<style>
.stApp {background:#0b1220;color:#e8edf7}
[data-testid="stSidebar"] {background:#111b2d}
.block-container {padding-top:1.7rem; padding-bottom:2rem}
.eiq-card {background:linear-gradient(135deg,#17243a,#101a2c);border:1px solid #263750;border-radius:16px;padding:18px 20px}
.eiq-muted {color:#91a3bd;font-size:0.9rem}
[data-testid="stMetric"] {background:#152238;border:1px solid #273b57;padding:14px;border-radius:14px}
</style>''', unsafe_allow_html=True)


@st.cache_data(show_spinner='Loading Ames Housing data...')
def load_data():
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    return df

df = load_data()
if df is None:
    st.title('🏠 EstateIQ')
    st.error('Dataset not found. Please place the Kaggle training file at `data/train.csv` beside this app.')
    st.info('Expected folder structure: app.py → data → train.csv')
    st.stop()
if 'SalePrice' not in df.columns:
    st.error("This dataset doesn't contain the required target column `SalePrice`. Please use the Ames Housing train.csv dataset.")
    st.stop()

st.sidebar.markdown('## 🏠 EstateIQ')
st.sidebar.caption('Real Estate Intelligence Platform')
page = st.sidebar.radio('Navigate', ['Overview', 'Market Analytics', 'Neighborhood Explorer', 'AI Price Predictor', 'Model Lab'])
st.sidebar.markdown('---')
st.sidebar.caption('Dataset: Ames Housing · Kaggle')

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
price = df['SalePrice']

if page == 'Overview':
    st.title('🏠 EstateIQ')
    st.markdown('### Real Estate Intelligence Dashboard')
    st.caption('Explore the Ames Housing dataset, uncover market patterns, and estimate property values.')
    c1,c2,c3,c4 = st.columns(4)
    c1.metric('Properties', f'{len(df):,}')
    c2.metric('Average Sale Price', f'${price.mean():,.0f}')
    c3.metric('Median Sale Price', f'${price.median():,.0f}')
    c4.metric('Price Range', f'${price.min():,.0f} – ${price.max():,.0f}')
    left,right = st.columns(2)
    with left:
        st.subheader('Sale Price Distribution')
        fig = px.histogram(df, x='SalePrice', nbins=40, color_discrete_sequence=['#55c2ff'])
        fig.update_layout(template='plotly_dark', height=350, margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader('Average Price by Overall Quality')
        if 'OverallQual' in df.columns:
            chart = df.groupby('OverallQual', as_index=False)['SalePrice'].mean()
            fig = px.bar(chart, x='OverallQual', y='SalePrice', color='SalePrice', color_continuous_scale='Blues')
            fig.update_layout(template='plotly_dark', height=350, coloraxis_showscale=False, margin=dict(l=10,r=10,t=20,b=10))
            st.plotly_chart(fig, use_container_width=True)
    st.subheader('Dataset preview')
    st.dataframe(df.head(12), use_container_width=True)

elif page == 'Market Analytics':
    st.title('📊 Market Analytics')
    st.caption('Understand price drivers and how property attributes relate to sale prices.')
    col1,col2 = st.columns(2)
    with col1:
        xcol = 'GrLivArea' if 'GrLivArea' in df.columns else numeric_cols[0]
        fig = px.scatter(df, x=xcol, y='SalePrice', opacity=.65, trendline='ols', color_discrete_sequence=['#60a5fa'])
        fig.update_layout(template='plotly_dark', height=420, title=f'Sale Price vs {xcol}')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        if 'YearBuilt' in df.columns:
            yr = df.copy()
            yr['Decade'] = (yr['YearBuilt']//10)*10
            grouped = yr.groupby('Decade', as_index=False)['SalePrice'].median()
            fig = px.line(grouped, x='Decade', y='SalePrice', markers=True)
            fig.update_layout(template='plotly_dark', height=420, title='Median Price by Construction Decade')
            st.plotly_chart(fig, use_container_width=True)
    st.subheader('Correlation with Sale Price')
    correlations = df[numeric_cols].corr(numeric_only=True)['SalePrice'].drop('SalePrice', errors='ignore').sort_values()
    top = pd.concat([correlations.head(8), correlations.tail(8)]).drop_duplicates()
    fig = px.bar(x=top.values, y=top.index, orientation='h', color=top.values, color_continuous_scale='RdBu')
    fig.update_layout(template='plotly_dark', height=500, title='Numeric Feature Correlations')
    st.plotly_chart(fig, use_container_width=True)

elif page == 'Neighborhood Explorer':
    st.title('📍 Neighborhood Explorer')
    if 'Neighborhood' not in df.columns:
        st.warning('Neighborhood column is missing in this CSV.')
    else:
        summary = df.groupby('Neighborhood').agg(Properties=('SalePrice','count'), MedianPrice=('SalePrice','median'), AveragePrice=('SalePrice','mean')).reset_index()
        summary = summary.sort_values('MedianPrice', ascending=False)
        low,high = int(price.quantile(.02)), int(price.quantile(.98))
        st.caption('Neighborhood-level comparison using median sale price.')
        fig = px.bar(summary, x='Neighborhood', y='MedianPrice', color='MedianPrice', color_continuous_scale='Blues', hover_data=['Properties','AveragePrice'])
        fig.update_layout(template='plotly_dark', height=480, xaxis_tickangle=-45, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        selected = st.selectbox('Choose a neighborhood to inspect', summary['Neighborhood'].tolist())
        subset = df[df['Neighborhood'] == selected]
        a,b,c = st.columns(3)
        a.metric('Homes in dataset', f'{len(subset):,}')
        b.metric('Median sale price', f'${subset.SalePrice.median():,.0f}')
        c.metric('Average sale price', f'${subset.SalePrice.mean():,.0f}')
        st.dataframe(subset.sort_values('SalePrice', ascending=False).head(15), use_container_width=True)

elif page == 'AI Price Predictor':
    st.title('🤖 AI Price Predictor')
    st.caption('Set a few property characteristics to generate an approximate price estimate. This demo trains a model from the loaded dataset.')
    feature_candidates = [c for c in ['OverallQual','GrLivArea','GarageCars','TotalBsmtSF','YearBuilt','FullBath','BedroomAbvGr','LotArea','Neighborhood'] if c in df.columns]
    if len(feature_candidates) < 2:
        st.warning('Not enough expected columns in the dataset to build the demo predictor.')
    else:
        with st.form('prediction_form'):
            inputs = {}
            cols = st.columns(2)
            for i,feat in enumerate(feature_candidates):
                with cols[i%2]:
                    if pd.api.types.is_numeric_dtype(df[feat]):
                        mn = float(df[feat].min()); mx = float(df[feat].max()); med = float(df[feat].median())
                        inputs[feat] = st.number_input(feat, min_value=mn, max_value=mx, value=med)
                    else:
                        vals = sorted(df[feat].dropna().astype(str).unique().tolist())
                        inputs[feat] = st.selectbox(feat, vals, index=0)
            submitted = st.form_submit_button('Estimate House Price', type='primary')
        if submitted:
            X = df[feature_candidates].copy()
            y = df['SalePrice']
            cat = X.select_dtypes(include=['object','category']).columns.tolist()
            num = X.select_dtypes(include=np.number).columns.tolist()
            pre = ColumnTransformer([('numeric', Pipeline([('impute', SimpleImputer(strategy='median'))]), num), ('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore'))]), cat)])
            model = Pipeline([('preprocess',pre),('model',RandomForestRegressor(n_estimators=160, random_state=42, min_samples_leaf=2, n_jobs=-1))])
            model.fit(X,y)
            pred = model.predict(pd.DataFrame([inputs]))[0]
            st.success('Prediction generated')
            st.metric('Estimated Sale Price', f'${pred:,.0f}')
            st.caption('This is an educational model estimate, not a professional appraisal or guaranteed market price.')

elif page == 'Model Lab':
    st.title('🧪 Model Lab')
    st.caption('Train a Random Forest model and inspect its performance on a holdout sample.')
    target = 'SalePrice'
    candidate = [c for c in ['OverallQual','GrLivArea','GarageCars','TotalBsmtSF','YearBuilt','FullBath','BedroomAbvGr','LotArea','Neighborhood','MSZoning','HouseStyle','KitchenQual','ExterQual'] if c in df.columns]
    if st.button('Train & Evaluate Model', type='primary'):
        X = df[candidate].copy(); y = df[target]
        cat = X.select_dtypes(include=['object','category']).columns.tolist()
        num = X.select_dtypes(include=np.number).columns.tolist()
        prep = ColumnTransformer([('num', Pipeline([('imputer', SimpleImputer(strategy='median'))]), num), ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))]), cat)])
        model = Pipeline([('prep',prep),('rf',RandomForestRegressor(n_estimators=180,random_state=42,min_samples_leaf=2,n_jobs=-1))])
        Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.2,random_state=42)
        with st.spinner('Training model...'):
            model.fit(Xtr,ytr); pred=model.predict(Xte)
        mae=mean_absolute_error(yte,pred); rmse=np.sqrt(mean_squared_error(yte,pred)); r2=r2_score(yte,pred)
        m1,m2,m3=st.columns(3); m1.metric('MAE',f'${mae:,.0f}'); m2.metric('RMSE',f'${rmse:,.0f}'); m3.metric('R²',f'{r2:.3f}')
        fig=px.scatter(x=yte,y=pred,labels={'x':'Actual Sale Price','y':'Predicted Sale Price'},opacity=.65)
        minv=min(float(yte.min()),float(pred.min())); maxv=max(float(yte.max()),float(pred.max()))
        fig.add_trace(go.Scatter(x=[minv,maxv],y=[minv,maxv],mode='lines',name='Ideal prediction'))
        fig.update_layout(template='plotly_dark',title='Actual vs Predicted',height=450)
        st.plotly_chart(fig,use_container_width=True)
        st.caption('Metrics are measured on a held-out test split. Lower MAE/RMSE and higher R² generally indicate better predictions.')
    else:
        st.info('Click the button to train and evaluate the model. This may take a short moment.')

st.markdown('---')
st.caption('EstateIQ · Educational project using the Ames Housing dataset')
