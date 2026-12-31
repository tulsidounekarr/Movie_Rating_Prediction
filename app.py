
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Movie Rating Prediction",
    page_icon="🎬",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    model_path = "movie_rating_model.pkl"
    if not os.path.exists(model_path):
        st.error("Trained model file not found!")
        st.stop()
    return joblib.load(model_path)

model = load_model()

# Header
st.title("🎬 Movie Rating Prediction System")
st.markdown(
    "### Predict IMDb movie ratings using Machine Learning"
)
st.write(
    "Enter the movie details below to estimate its IMDb rating."
)

st.divider()

# Movie details
st.subheader("🎥 Enter Movie Details")

col1, col2 = st.columns(2)

with col1:
    genre = st.text_input("Genre", "Drama")
    director = st.text_input("Director", "Gaurav Bakshi")
    actor1 = st.text_input("Actor 1", "Rasika Dugal")
    actor2 = st.text_input("Actor 2", "Vivek Ghamande")

with col2:
    actor3 = st.text_input("Actor 3", "Arvind Jangid")
    year = st.number_input(
        "Release Year", 1900, 2035, 2024
    )
    duration = st.number_input(
        "Duration (minutes)", 1, 500, 120
    )
    votes = st.number_input(
        "Number of Votes", 0, 10000000, 5000
    )

st.divider()

# Prediction button
if st.button("🎯 Predict Movie Rating", type="primary"):

    if not all([
        genre.strip(),
        director.strip(),
        actor1.strip(),
        actor2.strip(),
        actor3.strip()
    ]):
        st.error("Please fill in all movie details.")

    else:
        movie = pd.DataFrame({
            "Genre": [genre.strip()],
            "Director": [director.strip()],
            "Actor 1": [actor1.strip()],
            "Actor 2": [actor2.strip()],
            "Actor 3": [actor3.strip()],
            "Year": [int(year)],
            "Duration": [int(duration)],
            "Votes": [int(votes)]
        })

        try:
            prediction = model.predict(movie)[0]

            st.success("Prediction completed!")

            st.metric(
                "⭐ Predicted IMDb Rating",
                f"{prediction:.2f} / 10"
            )

            st.info(
                "This is an estimated rating generated "
                "by your Random Forest model."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

st.divider()

# Footer
st.markdown(
    """
    **Machine Learning Model:** Random Forest Regressor

    **Technologies:** Python | Pandas | Scikit-learn | Streamlit

    *Movie Rating Prediction Project*
    """
)
