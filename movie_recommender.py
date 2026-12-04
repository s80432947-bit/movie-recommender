"""
Movie Recommendation System (AI/ML)
-----------------------------------
Approaches:
  1. Content-based  : TF-IDF on genres/title + cosine similarity
  2. Collaborative  : Matrix factorization (Truncated SVD) on user-item ratings
  3. Hybrid         : Weighted blend of both

Install:  pip install pandas numpy scikit-learn
Run:
  python movie_recommender.py                      # demo + evaluation
  python movie_recommender.py --user 5 --top 10    # recommend for user 5
  python movie_recommender.py --movie "Toy Story"  # similar movies
  python movie_recommender.py --data ml-latest-small   # use real MovieLens data
      (download from https://grouplens.org/datasets/movielens/latest/)
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split


# ----------------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------------
def load_movielens(folder):
    movies = pd.read_csv(os.path.join(folder, "movies.csv"))
    ratings = pd.read_csv(os.path.join(folder, "ratings.csv"))
    return movies[["movieId", "title", "genres"]], ratings[["userId", "movieId", "rating"]]


def make_sample_data(n_users=300, seed=42):
    """Small synthetic dataset so the project runs with no download."""
    rng = np.random.default_rng(seed)
    catalog = [
        ("Toy Story", "Animation|Children|Comedy"), ("Shrek", "Animation|Comedy|Fantasy"),
        ("Finding Nemo", "Animation|Children|Comedy"), ("Frozen", "Animation|Children|Musical"),
        ("The Lion King", "Animation|Children|Musical"), ("Up", "Animation|Adventure|Comedy"),
        ("The Matrix", "Action|Sci-Fi|Thriller"), ("Inception", "Action|Sci-Fi|Thriller"),
        ("Interstellar", "Adventure|Drama|Sci-Fi"), ("Blade Runner", "Sci-Fi|Thriller"),
        ("Terminator 2", "Action|Sci-Fi"), ("Avatar", "Action|Adventure|Sci-Fi"),
        ("Die Hard", "Action|Thriller"), ("Mad Max: Fury Road", "Action|Adventure|Sci-Fi"),
        ("John Wick", "Action|Crime|Thriller"), ("The Dark Knight", "Action|Crime|Drama"),
        ("The Godfather", "Crime|Drama"), ("Goodfellas", "Crime|Drama"),
        ("Pulp Fiction", "Comedy|Crime|Drama"), ("Se7en", "Crime|Mystery|Thriller"),
        ("The Notebook", "Drama|Romance"), ("Titanic", "Drama|Romance"),
        ("La La Land", "Comedy|Drama|Musical|Romance"), ("Pride & Prejudice", "Drama|Romance"),
        ("Casablanca", "Drama|Romance|War"), ("The Shawshank Redemption", "Crime|Drama"),
        ("Forrest Gump", "Comedy|Drama|Romance"), ("Schindler's List", "Drama|War"),
        ("Saving Private Ryan", "Action|Drama|War"), ("Gladiator", "Action|Adventure|Drama"),
        ("The Conjuring", "Horror|Mystery|Thriller"), ("Get Out", "Horror|Mystery|Thriller"),
        ("A Quiet Place", "Drama|Horror|Sci-Fi"), ("Halloween", "Horror|Thriller"),
        ("The Shining", "Horror|Thriller"), ("Superbad", "Comedy"),
        ("The Hangover", "Comedy"), ("Bridesmaids", "Comedy|Romance"),
        ("Anchorman", "Comedy"), ("Step Brothers", "Comedy"),
        ("Lord of the Rings", "Adventure|Fantasy"), ("Harry Potter", "Adventure|Children|Fantasy"),
        ("Pirates of the Caribbean", "Action|Adventure|Fantasy"), ("Jurassic Park", "Action|Adventure|Sci-Fi"),
        ("Back to the Future", "Adventure|Comedy|Sci-Fi"), ("Parasite", "Comedy|Drama|Thriller"),
        ("Whiplash", "Drama|Music"), ("The Social Network", "Drama"),
        ("Fight Club", "Action|Crime|Drama"), ("Coco", "Animation|Children|Fantasy|Musical"),
    ]
    movies = pd.DataFrame(
        {"movieId": range(1, len(catalog) + 1),
         "title": [c[0] for c in catalog], "genres": [c[1] for c in catalog]}
    )
    all_genres = sorted({g for gs in movies.genres for g in gs.split("|")})
    rows = []
    for u in range(1, n_users + 1):
        liked = set(rng.choice(all_genres, size=3, replace=False))
        seen = rng.choice(movies.movieId, size=rng.integers(12, 30), replace=False)
        for m in seen:
            mg = set(movies.loc[movies.movieId == m, "genres"].iloc[0].split("|"))
            base = 2.5 + 1.8 * len(mg & liked) / max(len(mg), 1) + rng.normal(0, 0.5)
            rows.append((u, m, float(np.clip(round(base * 2) / 2, 0.5, 5.0))))
    return movies, pd.DataFrame(rows, columns=["userId", "movieId", "rating"])


# ----------------------------------------------------------------------------
# 2. CONTENT-BASED MODEL
# ----------------------------------------------------------------------------
class ContentRecommender:
    def __init__(self, movies):
        self.movies = movies.reset_index(drop=True)
        text = self.movies.genres.str.replace("|", " ", regex=False).str.replace("-", "", regex=False)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2))
        self.matrix = self.tfidf.fit_transform(text)
        self.sim = cosine_similarity(self.matrix)
        self.idx = pd.Series(self.movies.index, index=self.movies.title.str.lower())

    def similar_movies(self, title, n=10):
        key = title.lower()
        if key not in self.idx:
            matches = [t for t in self.idx.index if key in t]
            if not matches:
                raise ValueError(f"Movie '{title}' not found")
            key = matches[0]
        i = self.idx[key]
        scores = sorted(enumerate(self.sim[i]), key=lambda x: x[1], reverse=True)
        scores = [s for s in scores if s[0] != i][:n]
        out = self.movies.iloc[[s[0] for s in scores]][["title", "genres"]].copy()
        out["similarity"] = [round(s[1], 3) for s in scores]
        return out

    def user_profile_scores(self, user_ratings):
        """Score all movies from a user's liked-movie profile (rating-weighted)."""
        rated = self.movies[self.movies.movieId.isin(user_ratings.movieId)].index
        if len(rated) == 0:
            return np.zeros(len(self.movies))
        w = user_ratings.set_index("movieId").loc[self.movies.loc[rated, "movieId"], "rating"].values
        w = w - w.mean() if w.std() > 0 else w
        profile = np.asarray(self.matrix[rated].T.dot(w)).reshape(1, -1)
        return cosine_similarity(profile, self.matrix).ravel()


# ----------------------------------------------------------------------------
# 3. COLLABORATIVE FILTERING (SVD matrix factorization)
# ----------------------------------------------------------------------------
class SVDRecommender:
    def __init__(self, n_factors=20):
        self.n_factors = n_factors

    def fit(self, ratings):
        self.matrix = ratings.pivot_table(index="userId", columns="movieId", values="rating")
        self.user_mean = self.matrix.mean(axis=1)
        filled = self.matrix.sub(self.user_mean, axis=0).fillna(0).values
        k = min(self.n_factors, min(filled.shape) - 1)
        self.svd = TruncatedSVD(n_components=k, random_state=42)
        user_f = self.svd.fit_transform(filled)
        self.pred = pd.DataFrame(
            user_f @ self.svd.components_ + self.user_mean.values[:, None],
            index=self.matrix.index, columns=self.matrix.columns,
        ).clip(0.5, 5)
        return self

    def predict(self, user, movie):
        if user in self.pred.index and movie in self.pred.columns:
            return self.pred.loc[user, movie]
        return ratings_global_mean(self.matrix)

    def scores_for_user(self, user):
        return self.pred.loc[user] if user in self.pred.index else None


def ratings_global_mean(matrix):
    return float(np.nanmean(matrix.values))


# ----------------------------------------------------------------------------
# 4. HYBRID
# ----------------------------------------------------------------------------
class HybridRecommender:
    def __init__(self, movies, ratings, alpha=0.7, n_factors=20):
        self.movies, self.ratings, self.alpha = movies, ratings, alpha
        self.content = ContentRecommender(movies)
        self.cf = SVDRecommender(n_factors).fit(ratings)

    def recommend(self, user, n=10):
        user_r = self.ratings[self.ratings.userId == user]
        seen = set(user_r.movieId)
        cf = self.cf.scores_for_user(user)
        content = self.content.user_profile_scores(user_r)
        content = (content - content.min()) / (content.max() - content.min() + 1e-9)

        df = self.movies.copy()
        df["content"] = content
        if cf is not None:
            df["cf"] = df.movieId.map(cf).fillna(cf.mean())
            df["cf"] = (df.cf - 0.5) / 4.5  # scale to 0-1
            df["score"] = self.alpha * df.cf + (1 - self.alpha) * df.content
        else:  # cold-start user -> popularity + content
            pop = self.ratings.groupby("movieId").rating.mean()
            df["score"] = df.movieId.map(pop).fillna(0) / 5
        df = df[~df.movieId.isin(seen)].sort_values("score", ascending=False).head(n)
        df["predicted_rating"] = (df.score * 4.5 + 0.5).round(2) if cf is not None else (df.score * 5).round(2)
        return df[["title", "genres", "predicted_rating"]].reset_index(drop=True)


# ----------------------------------------------------------------------------
# 5. EVALUATION
# ----------------------------------------------------------------------------
def evaluate(movies, ratings, k=10):
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)
    cf = SVDRecommender(20).fit(train)
    preds = np.array([cf.predict(u, m) for u, m in zip(test.userId, test.movieId)])
    rmse = np.sqrt(np.mean((preds - test.rating.values) ** 2))
    mae = np.mean(np.abs(preds - test.rating.values))

    # Precision@k: of top-k recommended unseen movies, how many did user rate >= 4 in test?
    hits, total = 0, 0
    for u in test.userId.unique()[:100]:
        liked = set(test[(test.userId == u) & (test.rating >= 4)].movieId)
        if not liked or u not in cf.pred.index:
            continue
        seen = set(train[train.userId == u].movieId)
        top = cf.pred.loc[u].drop(labels=list(seen), errors="ignore").nlargest(k).index
        hits += len(liked & set(top))
        total += k
    print(f"RMSE: {rmse:.3f} | MAE: {mae:.3f} | Precision@{k}: {hits / max(total, 1):.3f}")


# ----------------------------------------------------------------------------
# 6. CLI
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Movie Recommendation System")
    ap.add_argument("--data", help="Path to MovieLens folder (movies.csv, ratings.csv)")
    ap.add_argument("--user", type=int, help="User ID to recommend for")
    ap.add_argument("--movie", help="Find movies similar to this title")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    movies, ratings = load_movielens(args.data) if args.data else make_sample_data()
    print(f"Loaded {len(movies)} movies, {ratings.userId.nunique()} users, {len(ratings)} ratings\n")

    if args.movie:
        print(f"Movies similar to '{args.movie}':")
        print(ContentRecommender(movies).similar_movies(args.movie, args.top).to_string(index=False))
        return

    if args.user:
        model = HybridRecommender(movies, ratings)
        print(f"Top {args.top} recommendations for user {args.user}:")
        print(model.recommend(args.user, args.top).to_string(index=False))
        return

    # Default demo
    print("== Model evaluation (SVD collaborative filtering) ==")
    evaluate(movies, ratings)
    demo_movie = movies.title.iloc[0]
    print(f"\n== Content-based: similar to '{demo_movie}' ==")
    print(ContentRecommender(movies).similar_movies(demo_movie, 5).to_string(index=False))
    uid = int(ratings.userId.iloc[0])
    print(f"\n== Hybrid recommendations for user {uid} ==")
    print(HybridRecommender(movies, ratings).recommend(uid, 5).to_string(index=False))


if __name__ == "__main__":
    main()
