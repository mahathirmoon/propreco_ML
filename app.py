import streamlit as st
import pandas as pd
import numpy as np
import faiss
import pickle
import re
import nltk
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import process, fuzz
from nltk.corpus import stopwords

# ── PAGE CONFIG ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bangladesh Property Finder",
    page_icon="🏠",
    layout="centered"
)

st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    
    .chat-user {
        background: #1e3a5f;
        color: white;
        padding: 12px 16px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
        text-align: right;
    }
    
    .chat-bot {
        background: #1a1a2e;
        color: white;
        padding: 12px 16px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        max-width: 90%;
    }
    
    .property-card {
        background: #16213e;
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
        color: white;
    }
    
    .property-title {
        font-size: 15px;
        font-weight: 600;
        color: #e2b96f;
        margin-bottom: 6px;
        text-transform: capitalize;
    }
    
    .property-meta {
        font-size: 13px;
        color: #a0aec0;
        margin: 2px 0;
    }
    
    .score-badge {
        background: #0f3460;
        color: #e2b96f;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 12px;
        float: right;
    }
    
    .parsed-tag {
        background: #0f3460;
        color: #63b3ed;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 12px;
        margin: 2px;
        display: inline-block;
    }

    div[data-testid="stChatInput"] {
        border-top: 1px solid #1a1a2e;
    }
</style>
""", unsafe_allow_html=True)


# ── LOAD ASSETS ─────────────────────────────────────────────────────
@st.cache_resource
def load_assets():
    nltk.download('stopwords', quiet=True)
    
    model              = SentenceTransformer("all-MiniLM-L6-v2")
    index              = faiss.read_index("property_index.faiss")
    scaler             = pickle.load(open("scaler.pkl", "rb"))
    neighborhood_list  = pickle.load(open("neighborhood_list.pkl", "rb"))
    df                 = pd.read_csv("properties_final.csv")
    X_normalized       = np.load("property_vectors.npy")
    title_embeddings   = np.load("title_embeddings.npy")
    
    # Parse adress_clean back to list
    import ast
    df["adress_clean"] = df["adress_clean"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )
    
    return model, index, scaler, neighborhood_list, df, X_normalized, title_embeddings

model, index, scaler, flat_neighborhood_list, df, X_normalized, title_embeddings = load_assets()
STOPWORDS = set(stopwords.words('english'))


# ── PIPELINE ────────────────────────────────────────────────────────
def extract_location(query):
    tokens = query.lower().strip().split()
    for i in range(len(tokens)-1):
        bigram = tokens[i] + " " + tokens[i+1]
        match, score, _ = process.extractOne(bigram, flat_neighborhood_list, scorer=fuzz.WRatio)
        if score >= 85:
            return match
    for token in tokens:
        if len(token) > 3:
            threshold = 75 if len(token) > 8 else 85
            match, score, _ = process.extractOne(token, flat_neighborhood_list, scorer=fuzz.WRatio)
            if score >= threshold:
                return match
    return None


def parse_query(query):
    query_lower = query.lower().strip()
    location    = extract_location(query_lower)
    
    bed_match = re.search(r"(\d+)\s*(bed|bedroom|bhk)", query_lower)
    beds      = int(bed_match.group(1)) if bed_match else None
    
    price_match = re.search(r"(\d+\.?\d*)\s*(k|thousand|lakh|lac)", query_lower)
    if price_match:
        val   = float(price_match.group(1))
        unit  = price_match.group(2)
        price = val * 1000 if unit in ["k", "thousand"] else val * 100000
    else:
        price = None
    
    semantic = query_lower
    semantic = re.sub(r"\d+\s*(bed|bedroom|bhk)", "", semantic)
    semantic = re.sub(r"(\d+\.?\d*)\s*(k|thousand|lakh|lac)", "", semantic)
    if location:
        semantic = semantic.replace(location, "")
    for token in query_lower.split():
        match, score, _ = process.extractOne(token, flat_neighborhood_list, scorer=fuzz.WRatio)
        if score >= 75:
            semantic = semantic.replace(token, "")
    semantic = " ".join([w for w in semantic.split() if w not in STOPWORDS and len(w) > 2]).strip()
    
    return {
        "location":  location,
        "beds":      beds,
        "price_max": price,
        "semantic":  semantic if semantic else None
    }


def search(query_string, top_n=5):
    parsed   = parse_query(query_string)
    messages = []
    
    # Build parsed tags string
    tags = []
    if parsed["location"]:  tags.append(f"📍 {parsed['location']}")
    if parsed["beds"]:      tags.append(f"🛏 {parsed['beds']} beds")
    if parsed["price_max"]: tags.append(f"💰 under {parsed['price_max']:,.0f} BDT")
    if parsed["semantic"]:  tags.append(f"🔍 {parsed['semantic']}")
    
    # Filter candidates
    mask = pd.Series([True] * len(df))
    if parsed["location"]:
        mask &= df["adress_clean"].apply(lambda x: parsed["location"] in x)
    if parsed["price_max"]:
        mask &= df["price"] <= parsed["price_max"]
    
    candidates = df[mask]
    warning    = None
    
    if candidates.empty and parsed["price_max"]:
        warning = f"No properties under {parsed['price_max']:,.0f} BDT in this area — showing closest matches"
        mask = pd.Series([True] * len(df))
        if parsed["location"]:
            mask &= df["adress_clean"].apply(lambda x: parsed["location"] in x)
        candidates = df[mask]
    
    if candidates.empty:
        candidates = df.copy()
    
    # Anchor selection
    if parsed["beds"]:
        bed_candidates = candidates[candidates["beds"] == parsed["beds"]]
        if not bed_candidates.empty:
            candidates = bed_candidates
    
    if parsed["semantic"]:
        query_title_vec      = model.encode([parsed["semantic"]])[0]
        candidate_title_vecs = title_embeddings[candidates.index]
        scores               = cosine_similarity([query_title_vec], candidate_title_vecs)[0]
        best_idx             = candidates.index[scores.argmax()]
    else:
        best_idx = candidates.index[0]
    
    # FAISS search
    query_vector       = X_normalized[best_idx:best_idx+1].copy()
    distances, indices = index.search(query_vector, k=top_n + 20)
    
    results = pd.DataFrame([{
        "title":   df.loc[idx, "title"],
        "address": df.loc[idx, "adress_y"],
        "price":   df.loc[idx, "price"],
        "area":    df.loc[idx, "area"],
        "beds":    df.loc[idx, "beds"],
        "score":   round(float(dist), 3)
    } for dist, idx in zip(distances[0], indices[0]) if idx != best_idx])
    
    if parsed["price_max"]:
        filtered = results[results["price"] <= parsed["price_max"]]
        if not filtered.empty:
            results = filtered
        else:
            warning = f"No properties under {parsed['price_max']:,.0f} BDT — showing closest matches"
    
    return parsed, tags, warning, results.head(top_n)


# ── UI ───────────────────────────────────────────────────────────────
st.markdown("## 🏠 Bangladesh Property Finder")
st.markdown("Ask me anything — *'3 bed gulshan'*, *'cheap flat mirpur under 20 thousand'*, *'spacious bashundhara'*")

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({
        "role": "assistant",
        "content": "👋 Hi! Tell me what kind of property you're looking for. You can say things like:\n\n• *2 bedroom gulshan*\n• *affordable flat mirpur under 20 thousand*\n• *spacious 3 bed bashundhara*"
    })

# Render chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-user">{msg["content"]}</div>', unsafe_allow_html=True)
    else:
        if msg.get("type") == "results":
            # Render parsed tags
            if msg.get("tags"):
                tags_html = " ".join([f'<span class="parsed-tag">{t}</span>' for t in msg["tags"]])
                st.markdown(f'<div class="chat-bot">I understood: {tags_html}</div>', unsafe_allow_html=True)
            
            # Warning if any
            if msg.get("warning"):
                st.markdown(f'<div class="chat-bot">⚠️ {msg["warning"]}</div>', unsafe_allow_html=True)
            
            # Result cards
            st.markdown('<div class="chat-bot">Here are the best matches I found:</div>', unsafe_allow_html=True)
            for _, row in msg["results"].iterrows():
                addr = row["address"]
                if isinstance(addr, list):
                    addr = ", ".join(addr)
                addr = addr.replace("[","").replace("]","").replace("'","")
                
                st.markdown(f"""
                <div class="property-card">
                    <span class="score-badge">{row['score']:.2f} match</span>
                    <div class="property-title">{row['title'].capitalize()}</div>
                    <div class="property-meta">📍 {addr}</div>
                    <div class="property-meta">💰 {row['price']:,.0f} BDT &nbsp;|&nbsp; 📐 {row['area']} sqft &nbsp;|&nbsp; 🛏 {int(row['beds'])} beds</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bot">{msg["content"]}</div>', unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("Search for a property..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.spinner("Searching..."):
        parsed, tags, warning, results = search(prompt)
    
    if results.empty:
        st.session_state.messages.append({
            "role": "assistant",
            "content": "😔 Sorry, I couldn't find any matching properties. Try a different location or relax your filters."
        })
    else:
        st.session_state.messages.append({
            "role":    "assistant",
            "type":    "results",
            "tags":    tags,
            "warning": warning,
            "results": results
        })
    
    st.rerun()
