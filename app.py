import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Sentiment Analyzer", page_icon="😊", layout="wide")
st.markdown("""<style>
.pos { background:#0d3b2e; border-left:4px solid #00d4ff; padding:15px; border-radius:10px; }
.neu { background:#2d2a1e; border-left:4px solid #ffd700; padding:15px; border-radius:10px; }
.neg { background:#3b0d0d; border-left:4px solid #ff6b6b; padding:15px; border-radius:10px; }
</style>""", unsafe_allow_html=True)

st.title("😊 Twitter Sentiment Analyzer")
st.markdown("**Author: Muhammad Mubashir** | NLP-powered multi-class sentiment detection")
st.markdown("---")

stop_words = {'i','me','my','we','our','you','your','he','she','it','its','the','a','an',
              'and','or','but','in','on','at','to','for','of','with','is','are','was','were',
              'be','been','have','has','this','that','these','those','will','would','could'}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    return ' '.join([w for w in text.split() if w not in stop_words and len(w)>2])

@st.cache_resource
def train_model():
    try:
        df = pd.read_csv('tweets_data.csv')
    except:
        pos = ["love this amazing great excellent wonderful fantastic best happy satisfied"]
        neg = ["terrible awful horrible worst disgusting bad poor disappointing waste failure"]
        neu = ["okay average normal fine acceptable standard typical moderate regular"]
        tweets = [pos[0]+f" {i}" for i in range(350)] + [neu[0]+f" {i}" for i in range(300)] + [neg[0]+f" {i}" for i in range(350)]
        labels = ['positive']*350 + ['neutral']*300 + ['negative']*350
        df = pd.DataFrame({'tweet':tweets,'sentiment':labels})
    df['clean'] = df['tweet'].apply(clean_text)
    tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1,2))
    X = tfidf.fit_transform(df['clean'])
    y = df['sentiment']
    clf = LogisticRegression(max_iter=500)
    clf.fit(X, y)
    return tfidf, clf, df

tfidf, clf, df = train_model()

def predict(text):
    cleaned = clean_text(text)
    vec     = tfidf.transform([cleaned])
    pred    = clf.predict(vec)[0]
    proba   = clf.predict_proba(vec)[0]
    classes = clf.classes_
    return pred, dict(zip(classes, proba))

def find_text_column(columns):
    preferred = ["tweet", "tweet_text", "text", "content", "full_text", "message", "body"]
    lower_columns = {str(col).lower(): col for col in columns}
    for name in preferred:
        if name in lower_columns:
            return lower_columns[name]
    return None

# Sidebar
with st.sidebar:
    st.header("📂 Options")
    mode = st.radio("Mode", ["Single Text","Batch CSV Analysis"])
    st.markdown("---")
    st.markdown("**Sentiment Labels:**\n- 😊 Positive\n- 😐 Neutral\n- 😡 Negative")

if mode == "Single Text":
    col1, col2 = st.columns([2,1])
    with col1:
        st.subheader("🔍 Analyze Text")
        user_text = st.text_area("Enter tweet or text:", height=120,
            placeholder="e.g. I absolutely love this product! Best purchase ever.")
        examples = st.expander("💡 Try example texts")
        with examples:
            ex_cols = st.columns(3)
            if ex_cols[0].button("😊 Positive"):  user_text = "I absolutely love this! Amazing quality, best purchase ever!"
            if ex_cols[1].button("😐 Neutral"):   user_text = "The product arrived on time. It's okay, nothing special."
            if ex_cols[2].button("😡 Negative"):  user_text = "Terrible product, waste of money. Very disappointed."

        if st.button("🔮 Analyze Sentiment", type="primary") and user_text:
            pred, proba = predict(user_text)
            emoji_map = {'positive':'😊','neutral':'😐','negative':'😡'}
            color_map  = {'positive':'pos','neutral':'neu','negative':'neg'}
            st.markdown(f"<div class='{color_map[pred]}'>"
                       f"<h2 style='margin:0'>{emoji_map[pred]} {pred.upper()}</h2>"
                       f"<p style='margin:4px 0 0 0;color:#aaa'>Confidence: {proba[pred]*100:.1f}%</p>"
                       f"</div>", unsafe_allow_html=True)
            st.markdown("#### Confidence Scores")
            for label, score in sorted(proba.items(), key=lambda x: -x[1]):
                color = {'positive':'#00d4ff','neutral':'#ffd700','negative':'#ff6b6b'}[label]
                st.markdown(f"**{emoji_map[label]} {label.capitalize()}**: {score*100:.1f}%")
                st.progress(score)

    with col2:
        st.subheader("📊 Dataset Stats")
        dist = df['sentiment'].value_counts()
        fig, ax = plt.subplots(figsize=(5,4))
        fig.patch.set_facecolor('#0e1117'); ax.set_facecolor('#0e1117')
        bars = ax.bar(dist.index, dist.values, color=['#00d4ff','#ffd700','#ff6b6b'], edgecolor='white')
        ax.set_title('Sentiment Distribution', color='white'); ax.tick_params(colors='white')
        [ax.spines[s].set_visible(False) for s in ['top','right']]
        for bar, val in zip(bars, dist.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5, str(val), ha='center', color='white')
        st.pyplot(fig)

else:
    st.subheader("📁 Batch CSV Analysis")
    uploaded = st.file_uploader("Upload CSV with a tweet text column", type="csv")
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        text_col = find_text_column(batch_df.columns)
        if text_col:
            with st.spinner("Analyzing..."):
                batch_df['sentiment'], batch_df['confidence'] = zip(*[
                    (p, max(pr.values())) for p, pr in [predict(t) for t in batch_df[text_col].fillna("").astype(str)]
                ])
            st.caption(f"Analyzed text from the `{text_col}` column.")
            st.success(f"✅ Analyzed {len(batch_df)} tweets!")
            cols = st.columns(3)
            for i, (sent, emoji) in enumerate([('positive','😊'),('neutral','😐'),('negative','😡')]):
                count = (batch_df['sentiment']==sent).sum()
                cols[i].metric(f"{emoji} {sent.capitalize()}", count, f"{count/len(batch_df)*100:.1f}%")
            st.dataframe(batch_df[[text_col,'sentiment','confidence']].round(3), use_container_width=True)
            csv = batch_df.to_csv(index=False).encode()
            st.download_button("📥 Download Results", csv, "sentiment_results.csv", "text/csv")
        else:
            st.error("CSV must include a text column such as tweet, tweet_text, text, content, full_text, message, or body.")
    else:
        st.info("Upload a CSV file with a tweet text column to analyze in bulk. TweetClaw exports usually work with `text` or `content` columns.")
