# Flix-It: A Semantic Movie Recommender

A content-based movie recommendation system that helps users discover movies based on what they want to watch, rather than relying solely on genres or popularity.

Users can describe the kind of movie they're looking for in natural language, select a genre, and choose one or more narrative themes (such as suspenseful, uplifting, dark, or thought-provoking). The system combines semantic similarity with theme-based ranking to generate personalized movie recommendations.

<img width="1459" height="704" alt="Screenshot 2026-12-27 at 11 26 14 PM" src="https://github.com/user-attachments/assets/6b129967-9bd4-4417-a9df-948591f8f999" />

## Project Overview

Traditional movie recommendation systems often rely on genre classifications, ratings, or viewing history. However, these approaches may not capture the specific atmosphere, emotional tone, or narrative qualities someone is looking for.
This project explores how **semantic search and natural language processing (NLP)** can make movie discovery more intuitive.

For example, a user could search for:

> A psychological thriller about deception, manipulation, and betrayal.

They could then select themes such as *tense*, and *suspenseful* to further refine the recommendations.

## How It Works

The recommendation system combines two approaches:

### 1. Semantic Search

Movie overviews are converted into numerical vector embeddings using the `sentence-transformers/all-MiniLM-L6-v2` model.

These embeddings are stored in a ChromaDB vector database. When a user enters a natural-language description, the system converts the query into an embedding and retrieves movies with similar semantic representations.

This allows the system to identify movies based on the meaning of a description, rather than requiring exact keyword matches.

### 2. Theme Classification and Ranking

To incorporate narrative tone and atmosphere, I implemented a zero-shot classification pipeline using Hugging Face Transformers and the `facebook/bart-large-mnli` model.

Each movie overview is evaluated against a predefined set of candidate themes, such as suspenseful, dark, inspiring, adventurous, and emotional.

The classifier assigns a score to each theme, indicating how strongly the movie overview relates to it.

These scores are saved alongside the movie dataset.

When users select themes in the dashboard, the system calculates an average theme score for each semantically retrieved movie and reranks the results accordingly.

### 3. Interactive Dashboard

The application is built using Gradio and provides an interface where users can:

- Describe the type of movie they want to watch.
- Filter recommendations by genre.
- Select multiple narrative themes.
- Browse recommended movies, including their posters, IMDb ratings, release years, and genres.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data cleaning and manipulation |
| Hugging Face Transformers | Zero-shot theme classification |
| BART-large-MNLI | Classification of movie narrative themes |
| LangChain | Embedding and vector database integration |
| Gradio | Interactive recommendation dashboard |
| Jupyter Notebook | Data exploration, preprocessing, and model experimentation |

## Dataset

The project uses the Kaggle **IMDb Top 1000 Movies and TV Shows** dataset.
The movie overviews are particularly important because they provide the textual descriptions used for semantic search and theme classification.

## Installation and Setup

### 1. Clone the repository

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the dashboard

Make sure the cleaned dataset, enriched dataset, ChromaDB database, and fallback poster are available in their expected locations.

Run:

```bash
python gradio-dashboard.py
```

Gradio will launch the application locally. Open the URL displayed in your terminal (typically `http://127.0.0.1:7860`) to access the dashboard.

**Note:** The first launch may take longer because the sentence-transformer model needs to be downloaded and initialized.

## Future Improvements

Potential directions for further development include:

- Expanding the dataset beyond the IMDb Top 1000.
- Exploring more sophisticated methods for combining semantic similarity and theme scores.
- Improving poster availability and handling broken image URLs.
---
