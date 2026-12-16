import joblib
import os
from sklearn.metrics.pairwise import cosine_similarity


LANGUAGE_MAP = {
    'en': 'English', 'es': 'Spanish', 'fr': 'French', 'de': 'German',
    'ja': 'Japanese', 'zh': 'Chinese', 'cn': 'Chinese', 'hi': 'Hindi',
    'ko': 'Korean', 'ne': 'Nepali', 'it': 'Italian', 'ru': 'Russian', 'pt': 'Portuguese',
    'tr': 'Turkish', 'nl': 'Dutch', 'sv': 'Swedish', 'da': 'Danish',
    'no': 'Norwegian', 'fi': 'Finnish', 'pl': 'Polish', 'cs': 'Czech',
    'hu': 'Hungarian', 'el': 'Greek', 'th': 'Thai', 'id': 'Indonesian',
    'he': 'Hebrew', 'ar': 'Arabic', 'fa': 'Persian', 'ur': 'Urdu',
    'vi': 'Vietnamese'
}


def format_language(code):
    if not code:
        return ""

    code_clean = str(code).strip()
    lower_code = code_clean.lower()

    if lower_code in LANGUAGE_MAP:
        return LANGUAGE_MAP[lower_code]

    return code_clean.title()


class MovieRecommender:

    def __init__(self):

        model_path = "model"

        self.df = joblib.load(
            os.path.join(model_path, "movies_df.pkl")
        )

        self.vectorizer = joblib.load(
            os.path.join(model_path, "vectorizer.pkl")
        )

        self.matrix = joblib.load(
            os.path.join(model_path, "tfidf_matrix.pkl")
        )

    def _format_movie_dict(self, movie):
        rel_date = str(movie.get("release_date", "") or "")
        release_year = rel_date[:4] if rel_date[:4].isdigit() else ""
        lang_code = str(movie.get("original_language", "") or "")

        return {
            "id": int(movie["id"]),
            "title": str(movie["title"]),
            "genres": str(movie.get("genres", "") or ""),
            "overview": str(movie.get("overview", "") or ""),
            "poster": str(movie.get("poster", "") or "") if movie.get("poster") else "",
            "vote_average": float(movie.get("vote_average", 0) or 0),
            "popularity": float(movie.get("popularity", 0) or 0),
            "release_date": rel_date,
            "year": release_year,
            "language": format_language(lang_code),
            "original_language": lang_code
        }

    def _format_recommendations(self, df_slice):
        result = []
        for _, movie in df_slice.iterrows():
            result.append(self._format_movie_dict(movie))
        return result

    def _normalize_genre_tokens(self, genre_value):
        if not genre_value:
            return set()

        value = str(genre_value).replace("/", ",")
        tokens = [token.strip().lower() for token in value.split(",") if token.strip()]
        return set(tokens)

    def _normalize_language(self, lang_value):
        if not lang_value:
            return ""

        lang_text = str(lang_value).strip()
        if not lang_text:
            return ""

        if len(lang_text) == 2:
            return format_language(lang_text).lower()

        return lang_text.lower()

    def _normalize_year(self, year_value):
        if year_value is None:
            return None

        year_text = str(year_value).strip()
        if not year_text:
            return None

        year_digits = year_text[:4]
        if year_digits.isdigit():
            return int(year_digits)

        return None

    def _normalize_mood(self, mood_value):
        if not mood_value:
            return ""

        return str(mood_value).strip().lower()

    # -----------------------------------
    # Recommend movies for a user with optional filters
    # -----------------------------------
    def recommend_for_user(self, user_movies=None, genre=None, language=None, year=None, top_n=20):

        filtered_df = self.df

        if genre:
            genre_str = str(genre).lower().strip()
            filtered_df = filtered_df[
                filtered_df["genres"].astype(str).str.lower().str.contains(genre_str, na=False)
            ]

        def language_matches(lang_value, requested_language):
            requested = str(requested_language or "").strip().lower()
            if not requested:
                return True

            lang_text = str(lang_value or "").strip().lower()
            if not lang_text:
                return False

            if lang_text == requested:
                return True

            if format_language(lang_text).lower() == requested:
                return True

            if format_language(requested).lower() == lang_text:
                return True

            return False

        if language:
            filtered_df = filtered_df[
                filtered_df["original_language"].astype(str).apply(
                    lambda l: language_matches(l, language)
                )
            ]

        if year:
            year_str = str(year).strip()
            filtered_df = filtered_df[
                filtered_df["release_date"].astype(str).str.startswith(year_str, na=False)
            ]

        if filtered_df.empty and (genre or language or year):
            return []

        if not user_movies:
            return self._format_recommendations(
                filtered_df.sort_values("popularity", ascending=False).head(top_n)
            )

        movie_indices = []

        for movie in user_movies:
            if movie is None:
                continue
            movie_name = str(movie).lower().strip()
            result = self.df[self.df["title_norm"] == movie_name]
            if not result.empty:
                movie_indices.append(result.index[0])

        if len(movie_indices) == 0:
            return self._format_recommendations(
                filtered_df.sort_values("popularity", ascending=False).head(top_n)
            )

        # Calculate similarity across all movies
        similarity = cosine_similarity(
            self.matrix[movie_indices],
            self.matrix
        )
        scores = similarity.mean(axis=0)

        # Sort candidate movies from filtered_df by similarity score
        candidate_indices = filtered_df.index.tolist()
        candidate_scores = [(idx, scores[idx]) for idx in candidate_indices]
        candidate_scores.sort(key=lambda x: x[1], reverse=True)

        watched = set([str(movie).lower().strip() for movie in user_movies])

        recommendations = []

        for idx, score in candidate_scores:
            movie = self.df.iloc[idx]
            if movie["title"].lower().strip() in watched:
                continue

            recommendations.append(self._format_movie_dict(movie))

            if len(recommendations) >= top_n:
                break

        return recommendations

    # -----------------------------------
    # Estimate a taste match score for a user
    # -----------------------------------
    def taste_match_score(self, user_movies, top_n=20, debug=False):
        if not user_movies:
            return 0

        preferences = {
            "genres": set(),
            "languages": set(),
            "years": set(),
            "moods": set()
        }

        movie_indices = []
        for movie in user_movies:
            if not movie:
                continue

            if isinstance(movie, dict):
                title = str(movie.get("title", "")).strip()
                genre = movie.get("genre") or movie.get("genres") or ""
                language = movie.get("language") or movie.get("original_language") or ""
                year = movie.get("year") or movie.get("release_date") or ""
                mood = movie.get("mood") or ""
            else:
                title = str(movie).strip()
                genre = ""
                language = ""
                year = ""
                mood = ""

            if not title:
                continue

            movie_name = title.lower().strip()
            result = self.df[self.df["title_norm"] == movie_name]
            if not result.empty:
                movie_indices.append(result.index[0])
                row = result.iloc[0]
                if not genre:
                    genre = row.get("genres", "")
                if not language:
                    language = row.get("original_language", "")
                if not year:
                    year = row.get("release_date", "")

            preferences["genres"].update(self._normalize_genre_tokens(genre))

            normalized_language = self._normalize_language(language)
            if normalized_language:
                preferences["languages"].add(normalized_language)

            normalized_year = self._normalize_year(year)
            if normalized_year is not None:
                preferences["years"].add(normalized_year)

            normalized_mood = self._normalize_mood(mood)
            if normalized_mood:
                preferences["moods"].add(normalized_mood)

        has_mood_column = "mood" in self.df.columns
        similarity_score_vector = [0.0] * len(self.df)
        if movie_indices:
            similarity = cosine_similarity(
                self.matrix[movie_indices],
                self.matrix
            )
            similarity_score_vector = similarity.mean(axis=0)

        watched_set = set(movie_indices)
        candidate_scores = []

        for idx in range(len(self.df)):
            if idx in watched_set:
                continue

            movie = self.df.iloc[idx]
            genre_score = 0.0
            if preferences["genres"]:
                candidate_genres = self._normalize_genre_tokens(movie.get("genres", ""))
                if candidate_genres:
                    genre_score = len(candidate_genres & preferences["genres"]) / len(candidate_genres)

            language_score = 0.0
            if preferences["languages"]:
                candidate_language = self._normalize_language(movie.get("original_language", ""))
                if candidate_language in preferences["languages"]:
                    language_score = 1.0

            year_score = 0.0
            if preferences["years"]:
                candidate_year = self._normalize_year(movie.get("release_date", ""))
                if candidate_year in preferences["years"]:
                    year_score = 1.0

            mood_score = 0.0
            if preferences["moods"] and has_mood_column:
                candidate_mood = self._normalize_mood(movie.get("mood", ""))
                if candidate_mood in preferences["moods"]:
                    mood_score = 1.0

            similarity_score = float(similarity_score_vector[idx]) if len(similarity_score_vector) > 0 else 0.0

            weight_map = {
                "genre": 0.40 if preferences["genres"] else 0.0,
                "language": 0.20 if preferences["languages"] else 0.0,
                "year": 0.15 if preferences["years"] else 0.0,
                "mood": 0.15 if preferences["moods"] and has_mood_column else 0.0,
                "similarity": 0.10 if movie_indices else 0.0
            }
            total_weight = sum(weight_map.values())
            if total_weight == 0:
                continue

            normalized_weights = {key: value / total_weight for key, value in weight_map.items() if value > 0}
            candidate_score = (
                genre_score * normalized_weights.get("genre", 0.0)
                + language_score * normalized_weights.get("language", 0.0)
                + year_score * normalized_weights.get("year", 0.0)
                + mood_score * normalized_weights.get("mood", 0.0)
                + similarity_score * normalized_weights.get("similarity", 0.0)
            ) * 100

            candidate_scores.append(candidate_score)

        if not candidate_scores:
            return 0

        top_scores = sorted(candidate_scores, reverse=True)[:top_n]
        avg_top_score = sum(top_scores) / len(top_scores)

        if debug:
            print("TasteMatch debug:\n",
                  "  movie_indices=", movie_indices,
                  "\n  genres=", sorted(preferences["genres"]),
                  "\n  languages=", sorted(preferences["languages"]),
                  "\n  years=", sorted(preferences["years"]),
                  "\n  moods=", sorted(preferences["moods"]),
                  "\n  has_mood_column=", has_mood_column,
                  "\n  top_scores=", [round(x, 2) for x in top_scores[:5]],
                  "\n  avg_top_score=", round(avg_top_score, 2)
                  )
        return min(100, max(0, round(avg_top_score)))

    # -----------------------------------
    # Recommend based on one movie
    # -----------------------------------
    def recommend(self, movie_title, top_n=10):
        return self.recommend_for_user(
            [movie_title],
            top_n=top_n
        )

    # -----------------------------------
    # Popular movies fallback
    # -----------------------------------
    def _fallback(self, top_n=20, genre=None, language=None, year=None):
        return self.recommend_for_user(
            user_movies=None,
            genre=genre,
            language=language,
            year=year,
            top_n=top_n
        )