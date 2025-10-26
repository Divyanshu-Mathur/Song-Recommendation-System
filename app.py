import streamlit as st
import pandas as pd
import numpy as np
import joblib
import faiss
import requests
from PIL import Image
from io import BytesIO
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
import os
from dotenv import load_dotenv

load_dotenv()
CLIENT_ID = os.getenv("CLIENT_ID")
CLIENT_SECRET = os.getenv("CLIENT_SECRET")

sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials(
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET
))

st.set_page_config(page_title="Song Recommender", layout="wide")
st.title("Song Recommendation System")
st.markdown("Find songs similar to your favorite track using audio features + artist similarity")

def load_resources():
    print("Loading models...")
    df = pd.read_pickle("data_cleaned.pkl")
    X_final = np.load("X_final.npy")
    index = faiss.read_index("faiss_index.bin")
    preprocessors = joblib.load("preprocessors.pkl")
    print("successfully loaded all requirements")
    return df, X_final, index, preprocessors

data, X_final, index, preprocessors = load_resources()


def get_song_image(song_name, artist_name):
    query = f"{song_name} {artist_name}"
    print(song_name,"->",artist_name)
    try:
        results = sp.search(q=query, type="track", limit=1)
        items = results["tracks"]["items"]
        if items:
            image_url = items[0]["album"]["images"][0]["url"]
            response = requests.get(image_url)
            return Image.open(BytesIO(response.content))
    except Exception as e:
        print("Error fetching image:", e)
    return Image.open(requests.get("https://i.postimg.cc/0QNxYz4V/social.png", stream=True).raw)


def recommend_faiss_sparse(song_name, df=data, index=index, X_final=X_final, top_n=10):
    matches = df[df['name'].str.lower() == song_name.lower()]
    if matches.empty:
        return None
    idx = matches.index[0]
    query_vector = X_final[idx].reshape(1, -1)
    distances, indices = index.search(query_vector, top_n + 1)
    similar_idx = [i for i in indices[0] if i != idx][:top_n]
    return df.iloc[similar_idx][['name', 'artists', 'popularity']]


song_list = sorted(data["name"].unique().tolist())
song_input = st.selectbox("🎵 Choose a song", song_list, index=None, placeholder="Select a song...")

if song_input and st.button("Recommend"):
    with st.spinner("Fetching recommendations..."):
        recs = recommend_faiss_sparse(song_input)

    if recs is None:
        st.error("Song not found in dataset. Try another title.")
    else:
        num_cols = 5
        for i in range(0, len(recs), num_cols):
            cols = st.columns(num_cols)
            for j, idx in enumerate(range(i, min(i+num_cols, len(recs)))):
                row = recs.iloc[idx]
                artist_display = eval(row['artists']) if isinstance(row['artists'], str) else row['artists']
                artist_display = ", ".join(artist_display)
                song_image = get_song_image(row['name'], artist_display.split(",")[0])
                with cols[j]:
                    st.image(song_image, width=200)
                    st.write(f"**{row['name']}**")
                    st.write(f"Artist: {artist_display}")
                    st.write(f"Popularity: {row['popularity']}")
