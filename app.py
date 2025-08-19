import streamlit as st
import pandas as pd
from apyori import apriori

# Load dataset
dataset = pd.read_csv('movie_recommendation_data.csv', header=None)

# Preprocess transactions
transactions = dataset.apply(lambda row: row.dropna().tolist(), axis=1).tolist()

# Run Apriori algorithm
results = list(apriori(transactions, min_support=0.003, min_confidence=0.2, min_lift=2, min_length=2))

# Get all unique movie titles
all_movies = sorted(set(item for transaction in transactions for item in transaction if isinstance(item, str)))

# Convert all rules into lowercase for matching
def recommend_movie(movie_name, rules_list):
    movie_name_lower = movie_name.strip().lower()
    recommendations = set()

    for rule in rules_list:
        for stat in rule.ordered_statistics:
            base_items = [item.strip().lower() for item in stat.items_base]
            add_items = [item.strip() for item in stat.items_add]

            # Check if the movie is part of the base items
            if movie_name_lower in base_items:
                for item in add_items:
                    if item.strip().lower() != movie_name_lower:
                        recommendations.add(item.strip())

            # Also check if the movie is part of the added items (reverse match)
            elif movie_name_lower in [item.strip().lower() for item in stat.items_add]:
                for item in stat.items_base:
                    if item.strip().lower() != movie_name_lower:
                        recommendations.add(item.strip())

    return sorted(recommendations)

# Streamlit UI
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered", initial_sidebar_state="auto")

st.title("🎬 Movie Recommendation System")
st.markdown("Enter a movie name to get recommendations based on user watch history.")

# Choose input method
input_mode = st.radio("Choose input mode:", ["Search Box", "Dropdown"], horizontal=True)

# Movie input field
movie = None
if input_mode == "Search Box":
    movie = st.text_input("Enter a movie name")
else:
    movie = st.selectbox("Select a movie:", all_movies)

# Recommendations
if movie:
    recommendations = recommend_movie(movie, results)

    if recommendations:
        st.markdown("### 🟩 Recommended Movies:")
        for rec in recommendations:
            st.write(f"👉 {rec}")
    else:
        st.warning("No recommendations found for this movie.")
