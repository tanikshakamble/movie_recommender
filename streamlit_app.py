import streamlit as st
import pandas as pd
from apyori import apriori

# Load your dataset
dataset = pd.read_csv('netflix_recommendations.csv', header=None)

# Preprocess transactions
transactions = dataset.apply(lambda row: row.dropna().tolist(), axis=1).tolist()

# Run Apriori algorithm
results = list(apriori(transactions, min_support=0.003, min_confidence=0.2, min_lift=2, min_length=2))

# Get all unique movie titles (for dropdown/search support)
all_movies = sorted(set(item for transaction in transactions for item in transaction if isinstance(item, str)))

# Define recommendation function
def recommend_movie(movie_name, rules_list):
    movie_name_lower = movie_name.lower()
    recommendations = set()

    for rule in rules_list:
        for stat in rule.ordered_statistics:
            base_items = [item.lower() for item in stat.items_base]
            if movie_name_lower in base_items:
                for item in stat.items_add:
                    if item.lower() != movie_name_lower:
                        recommendations.add(item)

    return list(recommendations)



# Streamlit UI
st.title("🎬 Movie Recommendation System")
st.markdown("Get movie suggestions based on association rules mined from user baskets.")

movie = st.text_input("Enter a movie name")

if movie:
    recommendations = recommend_movie(movie, results)
    if recommendations:
        st.subheader("Recommended Movies:")
        for rec in recommendations:
            st.write("- " + rec)
    else:
        st.write("No recommendations found for this movie.")