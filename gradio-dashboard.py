import pandas as pd
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import re

import gradio as gr

# Load dataset
PROJECT_DIR = Path(__file__).resolve().parent
FALLBACK_POSTER = str(PROJECT_DIR / "cover-not-found.jpg")
df = pd.read_csv(PROJECT_DIR / "notebooks" / "data_cleaned_with_themes.csv")

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load existing Chroma database
vector_db = Chroma(
    collection_name="movie_recommender",
    embedding_function=embedding_model,
    persist_directory=str(PROJECT_DIR / "chroma_db")
)

# Themes used by the zero-shot classifier
candidate_labels = [
    "Suspenseful", "Tense", "Dark", "Frightening", "Melancholic",
    "Lighthearted", "Uplifting",
    "Inspiring", "Thought-Provoking",
    "Exciting", "Adventurous", "Emotional"
]


def retrieve_semantic_recommendations(
    query: str,
    category: str = "All",
    selected_themes: list = None,
    initial_top_k: int = 50,
    final_top_k: int = 16
) -> pd.DataFrame:

    # Step 1: Retrieve semantically similar movies
    recs = vector_db.similarity_search(
        query,
        k=initial_top_k
    )

    movie_recs = pd.DataFrame(
        [rec.metadata for rec in recs]
    )

    if movie_recs.empty:
        return movie_recs

    # Step 2: Add theme scores from the enriched dataset
    theme_data = df[["id"] + candidate_labels].copy()

    movie_recs["id"] = movie_recs["id"].astype(str)
    theme_data["id"] = theme_data["id"].astype(str)

    movie_recs = movie_recs.merge(
        theme_data,
        on="id",
        how="left"
    )

    # Step 3: Filter by genre, if a genre was selected
    if category != "All":
        movie_recs = movie_recs[
            movie_recs["genre"].apply(
                lambda x: category in [
                    g.strip() for g in x.split(",")
                ] if isinstance(x, str) else False
            )
        ]

    # Step 4: Rank by selected themes
    if selected_themes:
        movie_recs["theme_score"] = movie_recs[
            selected_themes
        ].mean(axis=1)

        movie_recs = movie_recs.sort_values(
            by="theme_score",
            ascending=False
        )

    return movie_recs.head(final_top_k)

# Format recommendations
def recommend_movies(
    query: str,
    category: str,
    selected_themes: list
):

    recommendations = retrieve_semantic_recommendations(
        query,
        category,
        selected_themes
    )

    results = []

    for _, row in recommendations.iterrows():

        poster = row["poster"]

        if not isinstance(poster, str) or not poster.strip() or poster.lower() == "nan":
            poster = FALLBACK_POSTER

        else:
            poster = re.sub(
                r"_V1_.*\.jpg$",
                "_V1_.jpg",
                poster
            )

        description = row["genre"]

        caption = (
            f"{row['title']} ({row['year']})\n"
            f"IMDb: {row['rating']} | {description}"
        )

        results.append((poster, caption))

    return results

# Create genre dropdown options
genres = sorted({
    genre.strip()
    for movie_genres in df["Genre"].dropna()
    for genre in movie_genres.split(",")
})

categories = ["All"] + genres


# Create Gradio dashboard
with gr.Blocks(theme=gr.Theme.from_hub("harsh8001/skymist")) as dashboard:

    gr.Markdown("# 🎬 Flix-It")
    gr.Markdown("### Your go-to semantic movie and TV show recommender")

    with gr.Row():

        user_query = gr.Textbox(
            label="Describe the movie you want to watch:",
            placeholder="e.g., A psychological thriller about deception and betrayal"
        )

        category_dropdown = gr.Dropdown(
            choices=categories,
            label="Select a genre:",
            value="All"
        )

        theme_dropdown = gr.Dropdown(
            choices=candidate_labels,
            label="Select themes:",
            multiselect=True,
            value=[]
        )

    submit_button = gr.Button("Find recommendations")

    gr.Markdown("### Recommended Movies")

    output = gr.Gallery(
        label="Recommended Movies",
        columns=4,
        rows=4,
        height=800,
        object_fit="contain",
        preview=True
    )

    submit_button.click(
        fn=recommend_movies,
        inputs=[
            user_query,
            category_dropdown,
            theme_dropdown
        ],
        outputs=output
    )


if __name__ == "__main__":
    dashboard.launch()