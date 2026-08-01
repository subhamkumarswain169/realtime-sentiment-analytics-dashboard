import streamlit as st
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import os

# Page Config
st.set_page_config(
    page_title="Real-Time Sentiment Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

# VADER Analyzer Engine
@st.cache_resource
def load_analyzer():
    return SentimentIntensityAnalyzer()

analyzer = load_analyzer()

def analyze_sentiment(text):
    scores = analyzer.polarity_scores(str(text))
    compound = scores['compound']
    if compound >= 0.05:
        return 'Positive', compound
    elif compound <= -0.05:
        return 'Negative', compound
    else:
        return 'Neutral', compound

# Header Title
st.title("📊 Real-Time Sentiment Analysis Dashboard")
st.markdown("Analyze social media sentiment dynamically using VADER & TextBlob NLP engines.")
st.markdown("---")

# Navigation Menu
st.sidebar.title("📌 Dashboard Menu")
mode = st.sidebar.radio("Select Analysis Mode:", ["Live Single Text", "Dataset Batch Analysis"])

if mode == "Live Single Text":
    st.subheader("🔍 Single Text / Tweet Analyzer")
    user_text = st.text_area("Enter Tweet or Review Text:", "This product is absolutely amazing! I loved using it.")
    
    if st.button("Analyze Sentiment", type="primary"):
        if user_text.strip():
            sentiment, score = analyze_sentiment(user_text)
            tb_polarity = TextBlob(user_text).sentiment.polarity
            
            col1, col2, col3 = st.columns(3)
            col1.metric("VADER Score", f"{score:.2f}")
            col2.metric("TextBlob Polarity", f"{tb_polarity:.2f}")
            
            if sentiment == 'Positive':
                col3.success(f"Sentiment: {sentiment} 😊")
            elif sentiment == 'Negative':
                col3.error(f"Sentiment: {sentiment} 😡")
            else:
                col3.info(f"Sentiment: {sentiment} 😐")
        else:
            st.warning("Please enter valid text to analyze.")

elif mode == "Dataset Batch Analysis":
    st.subheader("📈 Kaggle Dataset Trends & Insights")
    
    csv_path = os.path.join("dataset", "tweets.csv")
    
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        
        # Text column detection (handles Kaggle variations)
        text_col = None
        for col in df.columns:
            if col.lower() in ['text', 'tweet', 'tweets', 'clean_text', 'tweet_text']:
                text_col = col
                break
        if not text_col:
            text_col = df.columns[0] # Fallback to first column
        
        # Perform Sentiment Analysis
        results = df[text_col].apply(analyze_sentiment)
        df['Sentiment'] = [r[0] for r in results]
        df['Score'] = [r[1] for r in results]
        
        # High Level KPIs
        total_tweets = len(df)
        pos_count = (df['Sentiment'] == 'Positive').sum()
        neu_count = (df['Sentiment'] == 'Neutral').sum()
        neg_count = (df['Sentiment'] == 'Negative').sum()
        
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Total Tweets", total_tweets)
        kpi2.metric("Positive", f"{pos_count} ({pos_count/total_tweets*100:.1f}%)")
        kpi3.metric("Neutral", f"{neu_count} ({neu_count/total_tweets*100:.1f}%)")
        kpi4.metric("Negative", f"{neg_count} ({neg_count/total_tweets*100:.1f}%)")
        
        st.markdown("---")
        
        # Visualizations
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.markdown("### Sentiment Breakdown")
            fig_pie = px.pie(
                df, 
                names='Sentiment', 
                color='Sentiment',
                color_discrete_map={'Positive': '#2ecc71', 'Neutral': '#95a5a6', 'Negative': '#e74c3c'},
                hole=0.4
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
        with col_chart2:
            st.markdown("### Sentiment Score Distribution")
            fig_hist = px.histogram(df, x='Score', color='Sentiment', nbins=20)
            st.plotly_chart(fig_hist, use_container_width=True)
            
        # WordCloud Section
        st.markdown("### ☁️ WordCloud Visualization")
        all_words = " ".join(df[text_col].astype(str).tolist())
        wordcloud = WordCloud(width=800, height=300, background_color='white').generate(all_words)
        
        fig_wc, ax = plt.subplots(figsize=(10, 4))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig_wc)
        
        # Data View
        st.markdown("### 📄 Processed Dataset")
        st.dataframe(df, use_container_width=True)
        
    else:
        st.error(f"Dataset file not found at `{csv_path}`. Please make sure `tweets.csv` is placed inside the `dataset` folder.")