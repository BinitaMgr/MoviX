import os
import re
from functools import wraps
from concurrent.futures import ThreadPoolExecutor, as_completed

import bcrypt
import requests

from flask import (
    Flask,
    flash,
    render_template,
    session,
    request,
    redirect,
    jsonify,
    url_for
)

from db import get_connection
from recommender import MovieRecommender, format_language

app = Flask(__name__)
app.secret_key = "movix-dev-secret-change-me"

# =====================================================
# FLASK APP
# =====================================================

app = Flask(__name__)
app.secret_key = "movix-dev-secret-change-me"


# =====================================================
# LOAD ML MODEL
# =====================================================

recommender = MovieRecommender()


# =====================================================
# TMDB INTEGRATION (posters + trailers)
# =====================================================
# Get a free API key at https://www.themoviedb.org/settings/api
# and set it as an environment variable before running the app:
#   Windows (PowerShell):  $env:TMDB_API_KEY="your_key_here"
#   Linux / macOS:         export TMDB_API_KEY="your_key_here"

TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "")
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

# Simple in-memory cache so we don't hit TMDB
# more than once per movie for the lifetime of the server.
_tmdb_media_cache = {}


def fetch_tmdb_media(tmdb_id):
    """
    Fetch poster + trailer info for a single movie from TMDB.
    Returns {"poster": <url or "">, "trailer_key": <youtube id or "">}
    """

    if not tmdb_id:
        return {"poster": "", "trailer_key": ""}

    if tmdb_id in _tmdb_media_cache and _tmdb_media_cache[tmdb_id].get("poster"):
        return _tmdb_media_cache[tmdb_id]

    result = {"poster": "", "trailer_key": ""}

    if not TMDB_API_KEY:
        try:
            url = f"https://www.themoviedb.org/movie/{tmdb_id}"
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
            resp = requests.get(url, headers=headers, timeout=5)
            if resp.ok:
                match = re.search(r'property=["\']og:image["\']\s+content=["\']([^"\']+)["\']', resp.text)
                if not match:
                    match = re.search(r'content=["\']([^"\']+)["\']\s+property=["\']og:image["\']', resp.text)
                if match:
                    result["poster"] = match.group(1)
        except Exception as e:
            print(f"Poster fallback scrape error for tmdb_id {tmdb_id}:", e)

        if result["poster"]:
            _tmdb_media_cache[tmdb_id] = result
        return result

    is_v4_token = TMDB_API_KEY.count(".") >= 2 and len(TMDB_API_KEY) > 100

    params = {"append_to_response": "videos"}
    headers = {}

    if is_v4_token:
        headers["Authorization"] = f"Bearer {TMDB_API_KEY}"
    else:
        params["api_key"] = TMDB_API_KEY

    try:
        details = requests.get(
            f"{TMDB_BASE_URL}/movie/{tmdb_id}",
            params=params,
            headers=headers,
            timeout=5
        )

        if details.ok:
            payload = details.json()

            poster_path = payload.get("poster_path")
            if poster_path:
                result["poster"] = TMDB_IMAGE_BASE + poster_path

            videos = (payload.get("videos") or {}).get("results", [])

            trailer = next(
                (
                    v for v in videos
                    if v.get("site") == "YouTube"
                    and v.get("type") == "Trailer"
                ),
                None
            )

            if not trailer and videos:
                trailer = next(
                    (v for v in videos if v.get("site") == "YouTube"),
                    None
                )

            if trailer:
                result["trailer_key"] = trailer.get("key", "")

        else:
            print(
                f"TMDB fetch failed for id {tmdb_id}: "
                f"HTTP {details.status_code} - {details.text[:200]}"
            )

    except requests.RequestException as e:
        print("TMDB fetch error:", e)

    _tmdb_media_cache[tmdb_id] = result
    return result


def fetch_tmdb_media_bulk(tmdb_ids):
    """
    Fetch TMDB media for many ids in parallel.
    Runs API call or fallback scraper for each tmdb_id.
    """

    results = {}
    to_fetch = [tid for tid in tmdb_ids if tid not in _tmdb_media_cache]

    if to_fetch:
        with ThreadPoolExecutor(max_workers=10) as pool:
            future_map = {
                pool.submit(fetch_tmdb_media, tid): tid
                for tid in to_fetch
            }

            for future in as_completed(future_map):
                tid = future_map[future]
                try:
                    future.result()
                except Exception:
                    pass

    for tid in tmdb_ids:
        results[tid] = _tmdb_media_cache.get(
            tid, {"poster": "", "trailer_key": ""}
        )

    return results


# =====================================================
# SYNC MOVIE CATALOGUE INTO MYSQL
# =====================================================
# Reviews / watchlist / favorites all store a movie_id that must
# match a row in the `movies` SQL table. The browsable catalogue
# comes from the ML recommender's dataset (TMDB ids), so we mirror
# those rows into `movies` (keyed by the same id) on startup.

def sync_movies_table():

    conn = get_connection()

    if conn is None:
        print("Skipping movie catalogue sync: no database connection.")
        return

    cursor = conn.cursor()

    try:

        rows = list(recommender.df.head(100).iterrows())
        ids = [int(row["id"]) for _, row in rows]
        media_map = fetch_tmdb_media_bulk(ids)

        for _, movie in rows:

            tmdb_id = int(movie["id"])
            title = str(movie.get("title", ""))[:255]
            rating = float(movie.get("vote_average", 0) or 0)
            genre = str(movie.get("genres", ""))[:100]
            language = str(movie.get("original_language", ""))[:50]
            popularity = float(movie.get("popularity", 0) or 0)
            description = str(movie.get("overview", ""))
            poster = media_map.get(tmdb_id, {}).get("poster", "")

            release_date = str(movie.get("release_date", "") or "")
            year = int(release_date[:4]) if release_date[:4].isdigit() else None

            cursor.execute("""
                INSERT INTO movies
                    (id, title, rating, genre, year, language,
                     popularity, description, poster)
                VALUES
                    (%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON DUPLICATE KEY UPDATE
                    title=VALUES(title),
                    rating=VALUES(rating),
                    genre=VALUES(genre),
                    year=VALUES(year),
                    language=VALUES(language),
                    popularity=VALUES(popularity),
                    description=VALUES(description),
                    poster=IF(VALUES(poster) <> '', VALUES(poster), poster)
            """, (
                tmdb_id, title, rating, genre, year,
                language, popularity, description, poster
            ))

        conn.commit()
        print(f"Movie catalogue synced ({len(rows)} movies).")

    except Exception as e:
        conn.rollback()
        print("Movie catalogue sync error:", e)

    finally:
        cursor.close()
        conn.close()


sync_movies_table()


# =====================================================
# HELPERS
# =====================================================

def current_user_id():
    return session.get("user_id")


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):

        if "user_id" not in session:

            if request.path.startswith("/api/"):
                return jsonify({
                    "success": False,
                    "message": "Login required"
                }), 401

            return redirect(url_for("login"))

        return view(*args, **kwargs)

    return wrapped


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):

        if "user_id" not in session:
            return redirect(url_for("login"))

        if not session.get("is_admin"):
            return jsonify({
                "success": False,
                "message": "Admin only"
            }), 403

        return view(*args, **kwargs)

    return wrapped


# =====================================================
# LANDING PAGE
# =====================================================

@app.route("/")
def landing_page():

    if "user_id" in session:

        if session.get("is_admin"):
            return redirect(url_for("admin_dashboard"))

        return redirect(url_for("home_page"))

    return render_template("landingpage.html")


# =====================================================
# SIGNUP
# =====================================================

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "GET":
        return render_template("signup.html")

    first_name = request.form.get("first_name", "").strip()
    last_name = request.form.get("last_name", "").strip()
    email = request.form.get("email", "").strip().lower()
    address = request.form.get("address", "").strip()
    password = request.form.get("password", "")

    if not first_name or not last_name or not email or not password:
        return render_template(
            "signup.html",
            error="Please fill all required fields."
        )

    hashed_password = bcrypt.hashpw(
        password.encode(),
        bcrypt.gensalt()
    ).decode()

    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    try:

        cursor.execute("""
            INSERT INTO users
            (
                first_name,
                last_name,
                email,
                address,
                password
            )
            VALUES
            (%s,%s,%s,%s,%s)
        """, (
            first_name,
            last_name,
            email,
            address,
            hashed_password
        ))

        conn.commit()

    except Exception:
        conn.rollback()

        return render_template(
            "signup.html",
            error="Email already exists."
        )

    finally:
        cursor.close()
        conn.close()

    return redirect(url_for("login"))


# =====================================================
# LOGIN
# =====================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "GET":
        return render_template("login.html")

    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute(
        "SELECT * FROM users WHERE email=%s",
        (email,)
    )
    user = cursor.fetchone()
    cursor.close()

    if user is None:
        conn.close()
        return render_template(
            "login.html",
            error="Invalid email or password."
        )

    if not bcrypt.checkpw(
            password.encode(),
            user["password"].encode()):
        conn.close()
        return render_template(
            "login.html",
            error="Invalid email or password."
        )

    if user.get("status") == "Blocked":
        conn.close()
        return render_template(
            "login.html",
            error="Your account has been blocked."
        )

    if user.get("status") == "Inactive":
        cursor_upd = conn.cursor()
        cursor_upd.execute(
            "UPDATE users SET status='Active' WHERE id=%s",
            (user["id"],)
        )
        conn.commit()
        cursor_upd.close()

    conn.close()

    # session["user_id"] = user["id"]
    # session["first_name"] = user["first_name"]
    # session["is_admin"] = bool(user.get("is_admin"))
    session["user_id"] = user["id"]
    session["first_name"] = user["first_name"]
    session["last_name"] = user["last_name"]
    session["is_admin"] = bool(user.get("is_admin"))

    if session["is_admin"]:
        return redirect(url_for("admin_dashboard"))

    return redirect(url_for("home_page"))


# =====================================================
# LOGOUT
# =====================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("landing_page"))


# =====================================================
# USER PAGES
# =====================================================

@app.route("/home")
@login_required
def home_page():

    conn = get_connection()

    if conn is None:
        return "Database connection failed.", 500

    cursor = conn.cursor(dictionary=True)

    try:

        user_id = session["user_id"]

        cursor.execute("""
            SELECT
                id,
                first_name,
                last_name,
                avatar
            FROM users
            WHERE id = %s
        """, (user_id,))

        user = cursor.fetchone()

        if not user:
            session.clear()
            return redirect(url_for("login"))

        cursor.execute("SELECT movie_id FROM watchlist WHERE user_id = %s", (user_id,))
        watchlist_ids = [row["movie_id"] for row in cursor.fetchall()]

        cursor.execute("SELECT movie_id FROM favorites WHERE user_id = %s", (user_id,))
        favorites_ids = [row["movie_id"] for row in cursor.fetchall()]

        return render_template(
            "index.html",
            user=user,
            user_watchlist=watchlist_ids,
            user_favorites=favorites_ids
        )

    finally:

        cursor.close()
        conn.close()


@app.route("/submit_review", methods=["POST"])
@login_required
def submit_review():
    data = request.get_json()

    title = data["title"]
    rating = data["rating"]
    review = data["review"]

    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    # Get movie id from title
    cursor.execute(
    "SELECT id FROM movies WHERE title LIKE %s",
    (f"%{title}%",)
    )
    movie = cursor.fetchone()

    if not movie:
        cursor.close()
        conn.close()
        return jsonify({
            "success": False,
            "message": "Movie not found."
        })

    cursor.execute("""
        INSERT INTO reviews
        (user_id, movie_id, rating, review_text)
        VALUES (%s, %s, %s, %s)
    """, (
        session["user_id"],
        movie["id"],
        rating,
        review
    ))

    conn.commit()

    cursor.close()
    conn.close()

    return jsonify({
        "success": True,
        "message": "Review submitted successfully."
    })


# =====================================================
# UPDATE PROFILE
# =====================================================




def init_db_schema():
    conn = get_connection()
    if conn:
        try:
            cursor = conn.cursor()
            cursor.execute("ALTER TABLE users ADD COLUMN avatar LONGTEXT")
            conn.commit()
            cursor.close()
        except Exception:
            pass
        finally:
            conn.close()


init_db_schema()


@app.route("/profile/update", methods=["POST"])
@login_required
def update_profile():

    data = request.get_json()

    first_name = data.get("first_name", "").strip()
    last_name = data.get("last_name", "").strip()
    email = data.get("email", "").strip().lower()
    address = data.get("address", "").strip()
    avatar = data.get("avatar", "")

    if not first_name or not last_name or not email:
        return jsonify({
            "success": False,
            "message": "First name, last name and email are required."
        }), 400

    conn = get_connection()

    if conn is None:
        return jsonify({
            "success": False,
            "message": "Database connection failed."
        }), 500

    cursor = conn.cursor(dictionary=True)

    try:

        cursor.execute("""
            SELECT id
            FROM users
            WHERE email=%s
            AND id!=%s
        """, (
            email,
            session["user_id"]
        ))

        existing = cursor.fetchone()

        if existing:
            return jsonify({
                "success": False,
                "message": "Email already exists."
            }), 400

        if avatar:
            cursor.execute("""
                UPDATE users
                SET
                    first_name=%s,
                    last_name=%s,
                    email=%s,
                    address=%s,
                    avatar=%s
                WHERE id=%s
            """, (
                first_name,
                last_name,
                email,
                address,
                avatar,
                session["user_id"]
            ))
        else:
            cursor.execute("""
                UPDATE users
                SET
                    first_name=%s,
                    last_name=%s,
                    email=%s,
                    address=%s
                WHERE id=%s
            """, (
                first_name,
                last_name,
                email,
                address,
                session["user_id"]
            ))

        conn.commit()

        session["first_name"] = first_name
        session["last_name"] = last_name

        return jsonify({
            "success": True,
            "message": "Profile updated successfully."
        })

    except Exception as e:

        try:
            conn.rollback()
        except Exception:
            pass

        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

    finally:
        cursor.close()
        conn.close()
@app.route("/profile")
@login_required
def profile_page():

    conn = get_connection()

    if conn is None:
        return "Database connection failed.", 500

    cursor = conn.cursor(dictionary=True)

    user_id = session["user_id"]

    # -------------------------
    # USER
    # -------------------------
    cursor.execute("""
        SELECT *
        FROM users
        WHERE id = %s
    """, (user_id,))
    user = cursor.fetchone()

    # -------------------------
    # COUNTS
    # -------------------------
    cursor.execute("SELECT COUNT(DISTINCT movie_id) AS total FROM watched WHERE user_id=%s", (user_id,))
    watched_count = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM watchlist WHERE user_id=%s", (user_id,))
    watchlist_count = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM favorites WHERE user_id=%s", (user_id,))
    favorites_count = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM reviews WHERE user_id=%s", (user_id,))
    reviews_count = cursor.fetchone()["total"]

    cursor.execute("""
        SELECT DISTINCT
            m.title,
            m.genre,
            m.language,
            m.year,
            m.mood
        FROM watched w
        JOIN movies m ON w.movie_id = m.id
        WHERE w.user_id = %s
    """, (user_id,))
    watched_movies = cursor.fetchall()

    # -------------------------
    # WATCHLIST
    # -------------------------
    cursor.execute("""
        SELECT
            m.id,
            m.title,
            m.poster,
            m.year,
            m.genre,
            m.rating,
            m.language,
            m.mood
        FROM watchlist w
        INNER JOIN movies m
            ON w.movie_id = m.id
        WHERE w.user_id = %s
        ORDER BY m.title ASC
    """, (user_id,))

    watchlist = cursor.fetchall()

    # -------------------------
    # FAVORITES
    # -------------------------
    cursor.execute("""
        SELECT
            m.id,
            m.title,
            m.poster,
            m.year,
            m.genre,
            m.rating,
            m.language,
            m.mood
        FROM favorites f
        INNER JOIN movies m
            ON f.movie_id = m.id
        WHERE f.user_id = %s
        ORDER BY m.title ASC
    """, (user_id,))

    favorites = cursor.fetchall()

    unique_user_movies = {}
    for row in favorites + watchlist + watched_movies:
        title = str(row.get("title") or "").strip()
        if not title:
            continue

        key = title.lower()
        if key in unique_user_movies:
            continue

        unique_user_movies[key] = {
            "title": title,
            "genre": row.get("genre") or "",
            "language": row.get("language") or "",
            "year": row.get("year") or "",
            "mood": row.get("mood") or ""
        }

    taste_match = recommender.taste_match_score(list(unique_user_movies.values()), debug=True)

    # -------------------------
    # REVIEWS
    # -------------------------
    cursor.execute("""
        SELECT
            r.id,
            r.movie_id,
            r.rating,
            r.review_text,
            r.status,
            r.created_at,
            m.title,
            m.poster,
            m.year
        FROM reviews r
        INNER JOIN movies m
            ON r.movie_id = m.id
        WHERE r.user_id = %s
        ORDER BY r.created_at DESC
    """, (user_id,))

    reviews = cursor.fetchall()

    cursor.close()
    conn.close()

    return render_template(
        "profile.html",
        user=user,
        watched_count=watched_count,
        watchlist_count=watchlist_count,
        favorites_count=favorites_count,
        reviews_count=reviews_count,
        taste_match=taste_match,
        watchlist=watchlist,
        favorites=favorites,
        reviews=reviews
    )

# =====================================================
# ADMIN PAGE
# =====================================================

@app.route("/admin")
@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("SELECT COUNT(*) AS total_users FROM users")
    total_users = cursor.fetchone()["total_users"]

    cursor.execute("SELECT COUNT(*) AS total_movies FROM movies")
    total_movies = cursor.fetchone()["total_movies"]

    cursor.execute("SELECT COUNT(*) AS pending_reviews FROM reviews WHERE status='Pending'")
    pending_reviews = cursor.fetchone()["pending_reviews"]

    cursor.execute("SELECT COUNT(*) AS total_reviews FROM reviews")
    total_reviews = cursor.fetchone()["total_reviews"]

    cursor.execute("""
        SELECT
            id,
            first_name,
            last_name,
            email,
            role,
            status,
            created_at
        FROM users
        WHERE is_admin = 0
        ORDER BY created_at DESC
        LIMIT 3
    """)
    recent_users = cursor.fetchall()

    cursor.execute("""
        SELECT
            id,
            title,
            genre,
            year,
            rating,
            status,
            created_at
        FROM movies
        ORDER BY created_at DESC
        LIMIT 5
    """)
    recent_movies = cursor.fetchall()

    cursor.close()
    conn.close()

    return render_template(
        "admin/admin_dashboard.html",
        total_users=total_users,
        total_movies=total_movies,
        pending_reviews=pending_reviews,
        total_reviews=total_reviews,
        recent_users=recent_users,
        recent_movies=recent_movies
    )

@app.route("/manage_users")
@admin_required
def manage_users_page():
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT
            id,
            first_name,
            last_name,
            email,
            role,
            status,
            created_at
        FROM users
        WHERE is_admin = 0
        ORDER BY created_at DESC
    """)

    users = cursor.fetchall()

    cursor.close()
    conn.close()

    return render_template(
        "admin/manage_users.html",
        users=users
    )


@app.route("/admin/users/<int:user_id>/toggle_status", methods=["POST"])
@admin_required
def admin_toggle_user_status(user_id):
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("SELECT status, first_name FROM users WHERE id = %s AND is_admin = 0", (user_id,))
    user = cursor.fetchone()

    if not user:
        cursor.close()
        conn.close()
        flash("User not found.", "error")
        return redirect(url_for("manage_users_page"))

    current_status = user.get("status") or "Active"
    new_status = "Inactive" if current_status == "Active" else "Active"

    cursor.execute("UPDATE users SET status = %s WHERE id = %s", (new_status, user_id))
    conn.commit()

    cursor.close()
    conn.close()

    flash(f"Status for {user['first_name']} changed to {new_status}.", "success")
    return redirect(url_for("manage_users_page"))


@app.route("/manage_movies")
@admin_required
def manage_movies_page():
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT
            id,
            title,
            rating,
            genre,
            year,
            language,
            mood,
            status,
            created_at
        FROM movies
        ORDER BY created_at DESC
    """)
    movies = cursor.fetchall()

    cursor.close()
    conn.close()

    return render_template("admin/manage_movies.html", movies=movies)


@app.route("/admin/movies", methods=["POST"])
@admin_required
def admin_add_movie():
    data = request.form or {}

    movie_id = data.get("movie_id")
    title = data.get("title", "").strip()
    rating = data.get("rating", "")
    genre = data.get("genre", "").strip()
    year = data.get("year", "")
    language = data.get("language", "").strip()
    popularity = data.get("popularity", "")
    mood = data.get("mood", "").strip()
    description = data.get("description", "").strip()
    poster = data.get("poster", "").strip()
    status = data.get("status", "Published").strip() or "Published"

    if not title:
        flash("Movie title is required.", "error")
        return redirect(url_for("manage_movies_page"))

    try:
        rating_value = float(rating) if rating else 0.0
    except ValueError:
        rating_value = 0.0

    try:
        year_value = int(year) if year else None
    except ValueError:
        year_value = None

    try:
        popularity_value = float(popularity) if popularity else 0.0
    except ValueError:
        popularity_value = 0.0

    conn = get_connection()
    cursor = conn.cursor()

    if movie_id:
        cursor.execute(
            """
                UPDATE movies
                SET title=%s,
                    rating=%s,
                    genre=%s,
                    year=%s,
                    language=%s,
                    popularity=%s,
                    mood=%s,
                    description=%s,
                    poster=%s,
                    status=%s
                WHERE id=%s
            """,
            (
                title,
                rating_value,
                genre,
                year_value,
                language,
                popularity_value,
                mood,
                description,
                poster,
                status,
                movie_id
            )
        )
        flash("Movie updated successfully.", "success")
    else:
        cursor.execute(
            """
                INSERT INTO movies
                (title, rating, genre, year, language, popularity, mood, description, poster, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                title,
                rating_value,
                genre,
                year_value,
                language,
                popularity_value,
                mood,
                description,
                poster,
                status
            )
        )
        flash("Movie added successfully.", "success")

    conn.commit()
    cursor.close()
    conn.close()

    return redirect(url_for("manage_movies_page"))


@app.route("/admin/movies/<int:movie_id>/delete", methods=["POST"])
@admin_required
def admin_delete_movie(movie_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM movies WHERE id=%s",
        (movie_id,)
    )
    conn.commit()
    cursor.close()
    conn.close()

    flash("Movie deleted successfully.", "success")
    return redirect(url_for("manage_movies_page"))


@app.route("/manage_watchlist")
@admin_required
def manage_watchlist_page():
    return render_template("admin/manage_watchlist.html")

@app.route("/manage_reviews")
@admin_required
def manage_reviews_page():
    return render_template("admin/manage_reviews.html")


@app.route("/api/admin/reviews")
@admin_required
def api_admin_reviews():
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT
            r.id,
            CONCAT(u.first_name, ' ', u.last_name) AS user_name,
            m.title AS movie_title,
            r.rating,
            r.review_text,
            r.status
        FROM reviews r
        JOIN users u ON r.user_id = u.id
        JOIN movies m ON r.movie_id = m.id
        ORDER BY r.created_at DESC
    """)

    reviews = cursor.fetchall()

    cursor.close()
    conn.close()

    return jsonify(reviews)

# =====================================================
# Review Code
# =====================================================
@app.route("/api/admin/reviews/<int:review_id>/approve", methods=["POST"])
@admin_required
def approve_review(review_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "UPDATE reviews SET status='Approved' WHERE id=%s",
        (review_id,)
    )

    conn.commit()
    cursor.close()
    conn.close()

    return jsonify({"success": True})

@app.route("/api/admin/reviews/<int:review_id>", methods=["DELETE"])
@admin_required
def delete_review(review_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM reviews WHERE id=%s",
        (review_id,)
    )

    conn.commit()
    cursor.close()
    conn.close()

    return jsonify({"success": True})

# =====================================================
# =====================================================
# MOVIES API
# =====================================================

@app.route("/api/movies")
def movies():

    data = recommender.df

    movie_rows = list(data.head(100).iterrows())
    ids = [int(row["id"]) for _, row in movie_rows]

    # Fetch posters (and trailer keys) from TMDB in parallel.
    media_map = fetch_tmdb_media_bulk(ids)

    movies = []

    for _, movie in movie_rows:

        tmdb_id = int(movie["id"])
        media = media_map.get(tmdb_id, {"poster": "", "trailer_key": ""})

        rel_date = str(movie.get("release_date", "") or "")
        rel_year = rel_date[:4] if rel_date[:4].isdigit() else ""
        lang_code = str(movie.get("original_language", "") or "")

        movies.append({
            "id": tmdb_id,
            "title": movie["title"],
            "rating": float(movie.get("vote_average", 0) or 0),
            "genre": movie.get("genres", ""),
            "year": rel_year,
            "release_date": rel_date,
            "language": format_language(lang_code),
            "original_language": lang_code,
            "description": movie.get("overview", ""),
            "poster": media["poster"] or movie.get("poster", "") or "",
            "trailer_key": media["trailer_key"]
        })

    # Append admin-created movie rows from the database.
    conn = get_connection()
    if conn:
        cursor = conn.cursor(dictionary=True)
        if ids:
            placeholder = ",".join(["%s"] * len(ids))
            query = f"""
                SELECT id, title, rating, genre, year, language,
                       popularity, description, poster, status
                FROM movies
                WHERE status = 'Published' AND id NOT IN ({placeholder})
                ORDER BY created_at DESC
            """
            cursor.execute(query, ids)
        else:
            cursor.execute("""
                SELECT id, title, rating, genre, year, language,
                       popularity, description, poster, status
                FROM movies
                WHERE status = 'Published'
                ORDER BY created_at DESC
            """)

        custom_movies = cursor.fetchall()
        cursor.close()
        conn.close()

        for m in custom_movies:
            movies.append({
                "id": int(m["id"]),
                "title": m["title"],
                "rating": float(m.get("rating") or 0),
                "genre": m.get("genre", "") or "",
                "year": str(m.get("year") or ""),
                "release_date": "",
                "language": format_language(m.get("language", "") or ""),
                "original_language": m.get("language", "") or "",
                "description": m.get("description", "") or "",
                "poster": m.get("poster", "") or "",
                "trailer_key": ""
            })

    return jsonify(movies)


def get_admin_movies(genre=None, language=None, year=None):
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute(
        """
            SELECT id, title, rating, genre, year, language,
                   popularity, description, poster, status
            FROM movies
            WHERE status = 'Published'
            ORDER BY created_at DESC
        """
    )
    custom_movies = cursor.fetchall()
    cursor.close()
    conn.close()

    if not (genre or language or year):
        return custom_movies

    requested_lang = str(language or "").strip().lower()
    requested_genre = str(genre or "").strip().lower()
    requested_year = str(year or "").strip()

    filtered = []
    for movie in custom_movies:
        movie_lang = str(movie.get("language") or "").strip().lower()
        movie_genre = str(movie.get("genre") or "").strip().lower()
        movie_year = str(movie.get("year") or "").strip()

        if requested_lang:
            if not (
                movie_lang == requested_lang
                or format_language(movie_lang).lower() == requested_lang
                or format_language(requested_lang).lower() == movie_lang
            ):
                continue

        if requested_genre and requested_genre not in movie_genre:
            continue

        if requested_year and not movie_year.startswith(requested_year):
            continue

        filtered.append(movie)

    return filtered


# =====================================================
# MOVIE MEDIA (poster + trailer, fetched on demand)
# =====================================================

@app.route("/api/movies/<int:movie_id>/media")
def api_movie_media(movie_id):

    media = fetch_tmdb_media(movie_id)

    trailer_url = (
        f"https://www.youtube.com/embed/{media['trailer_key']}"
        if media["trailer_key"] else ""
    )

    return jsonify({
        "success": True,
        "poster": media["poster"],
        "trailer_key": media["trailer_key"],
        "trailer_url": trailer_url,
        "tmdb_configured": bool(TMDB_API_KEY)
    })


@app.route("/api/debug/tmdb")
def debug_tmdb():
    if not TMDB_API_KEY:
        return jsonify({
            "configured": False,
            "message": "TMDB_API_KEY is not set on this server."
        })

    media = fetch_tmdb_media(19995)

    working = bool(media["poster"] or media["trailer_key"])

    return jsonify({
        "configured": True,
        "key_looks_like": (
            "v4 read access token"
            if TMDB_API_KEY.count(".") >= 2 and len(TMDB_API_KEY) > 100
            else "v3 api key"
        ),
        "test_movie": "Avatar (id 19995)",
        "working": working,
        "poster_found": bool(media["poster"]),
        "trailer_found": bool(media["trailer_key"]),
        "message": (
            "Looks good!" if working else
            "Key is set but the request failed — check the Flask terminal."
        )
    })


# =====================================================
# SINGLE MOVIE DETAILS
# =====================================================

def get_movie_detail(movie_id):
    conn = get_connection()
    movie = None

    if conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT *
            FROM movies
            WHERE id=%s
        """, (movie_id,))
        movie = cursor.fetchone()
        cursor.close()
        conn.close()

    if movie is None:
        row = recommender.df[recommender.df["id"] == movie_id]
        if row.empty:
            return None

        m = row.iloc[0]
        rel_date = str(m.get("release_date", "") or "")
        movie = {
            "id": int(m["id"]),
            "title": str(m["title"]),
            "rating": float(m.get("vote_average", 0) or 0),
            "genre": str(m.get("genres", "") or ""),
            "year": int(rel_date[:4]) if rel_date[:4].isdigit() else None,
            "language": format_language(m.get("original_language", "")),
            "description": str(m.get("overview", "") or ""),
            "poster": ""
        }

    media = fetch_tmdb_media(movie.get("id") if movie else movie_id)
    if media.get("poster"):
        movie["poster"] = media["poster"]

    movie["trailer_key"] = media.get("trailer_key", "")
    movie["trailer_url"] = (
        f"https://www.youtube.com/embed/{media['trailer_key']}"
        if media.get("trailer_key") else ""
    )
    movie["language"] = format_language(movie.get("language", ""))
    return movie

@app.route("/movie/<int:movie_id>")
@login_required
def movie_page(movie_id):
    movie = get_movie_detail(movie_id)
    if movie is None:
        return "Movie not found.", 404

    reviews = []
    in_watchlist = False
    in_favorites = False
    average_rating = 0.0
    total_reviews = 0

    conn = get_connection()
    if conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT
                r.rating,
                r.review_text,
                r.created_at,
                u.first_name,
                u.last_name
            FROM reviews r
            JOIN users u ON r.user_id = u.id
            WHERE r.movie_id = %s AND r.status = 'Approved'
            ORDER BY r.created_at DESC
        """, (movie_id,))
        reviews = cursor.fetchall()

        cursor.execute("""
            SELECT 1
            FROM watchlist
            WHERE user_id = %s AND movie_id = %s
            LIMIT 1
        """, (current_user_id(), movie_id))
        in_watchlist = cursor.fetchone() is not None

        cursor.execute("""
            SELECT 1
            FROM favorites
            WHERE user_id = %s AND movie_id = %s
            LIMIT 1
        """, (current_user_id(), movie_id))
        in_favorites = cursor.fetchone() is not None

        cursor.close()
        conn.close()

    if reviews:
        total_reviews = len(reviews)
        average_rating = round(sum([r["rating"] for r in reviews]) / total_reviews, 1)

    similar_movies = recommender.recommend(movie["title"], top_n=6)

    return render_template(
        "movie_detail.html",
        movie=movie,
        reviews=reviews,
        similar_movies=similar_movies,
        in_watchlist=in_watchlist,
        in_favorites=in_favorites,
        average_rating=average_rating,
        total_reviews=total_reviews
    )

@app.route("/api/movies/<int:movie_id>", methods=["GET"])
@login_required
def api_movie_detail(movie_id):

    conn = get_connection()
    movie = None
    if conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT *
            FROM movies
            WHERE id=%s
        """, (movie_id,))
        movie = cursor.fetchone()
        cursor.close()
        conn.close()

    if movie is None:
        row = recommender.df[recommender.df["id"] == movie_id]
        if not row.empty:
            m = row.iloc[0]
            rel_date = str(m.get("release_date", "") or "")
            movie = {
                "id": int(m["id"]),
                "title": str(m["title"]),
                "rating": float(m.get("vote_average", 0) or 0),
                "genre": str(m.get("genres", "") or ""),
                "year": int(rel_date[:4]) if rel_date[:4].isdigit() else None,
                "language": format_language(m.get("original_language", "")),
                "description": str(m.get("overview", "") or ""),
                "poster": ""
            }
        else:
            return jsonify({
                "success": False,
                "message": "Movie not found."
            }), 404

    media = fetch_tmdb_media(movie_id)
    # Only use the TMDB-fetched poster as a fallback when we don't already
    # have a poster stored for this movie. movies.id is only guaranteed to
    # match the real TMDB id for the first 100 seeded movies; for
    # admin-added/edited movies it's just an auto-increment id, so blindly
    # overwriting here can replace the correct poster with an unrelated
    # movie's poster fetched from the wrong TMDB id.
    if not movie.get("poster") and media.get("poster"):
        movie["poster"] = media["poster"]

    movie["trailer_key"] = media.get("trailer_key", "")
    movie["trailer_url"] = (
        f"https://www.youtube.com/embed/{media['trailer_key']}"
        if media.get("trailer_key") else ""
    )
    movie["language"] = format_language(movie.get("language", ""))

    movie["is_watchlist"] = False
    movie["is_favorite"] = False

    conn = get_connection()
    if conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT 1
            FROM watchlist
            WHERE user_id = %s AND movie_id = %s
            LIMIT 1
        """, (current_user_id(), movie_id))
        movie["is_watchlist"] = cursor.fetchone() is not None

        cursor.execute("""
            SELECT 1
            FROM favorites
            WHERE user_id = %s AND movie_id = %s
            LIMIT 1
        """, (current_user_id(), movie_id))
        movie["is_favorite"] = cursor.fetchone() is not None

        cursor.close()
        conn.close()

    similar = recommender.recommend(movie["title"], top_n=6)

    return jsonify({
        "success": True,
        "movie": movie,
        "similar": similar
    })


# =====================================================
# MOVIE RECOMMENDATION API
# =====================================================

@app.route("/api/recommendations", methods=["GET", "POST"])
@login_required
def api_recommendations():

    user_id = current_user_id()

    data = request.get_json(silent=True) if request.method == "POST" else {}
    data = data or {}

    genre = data.get("genre", "").strip()
    language = data.get("language", "").strip()
    year = str(data.get("year", "")).strip()

    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    # Get watched movies
    cursor.execute("""
        SELECT m.title
        FROM watched w
        JOIN movies m ON w.movie_id = m.id
        WHERE w.user_id=%s
    """, (user_id,))
    watched = [row["title"] for row in cursor.fetchall()]

    # Get favourite movies
    cursor.execute("""
        SELECT m.title
        FROM favorites f
        JOIN movies m ON f.movie_id = m.id
        WHERE f.user_id=%s
    """, (user_id,))
    favorites = [row["title"] for row in cursor.fetchall()]

    # Get watchlist movies
    cursor.execute("""
        SELECT m.title
        FROM watchlist w
        JOIN movies m ON w.movie_id = m.id
        WHERE w.user_id=%s
    """, (user_id,))
    watchlist_movies = [row["title"] for row in cursor.fetchall()]

    cursor.close()
    conn.close()

    user_movies = list(set(watched + favorites + watchlist_movies))

    try:

        recommendations = recommender.recommend_for_user(
            user_movies=user_movies,
            genre=genre,
            language=language,
            year=year,
            top_n=20
        )

        tmdb_recommendations = list(recommendations)

        admin_movies = get_admin_movies(genre=genre, language=language, year=year)
        for movie in admin_movies:
            if any(str(movie["id"]) == str(r["id"]) for r in tmdb_recommendations if isinstance(r, dict)):
                continue
            recommendations.append({
                "id": int(movie["id"]),
                "title": movie["title"],
                "rating": float(movie.get("rating") or 0),
                "genre": movie.get("genre") or "",
                "year": str(movie.get("year") or ""),
                "language": format_language(movie.get("language") or ""),
                "original_language": movie.get("language") or "",
                "description": movie.get("description") or "",
                "poster": movie.get("poster") or "",
                "trailer_key": "",
                "source": "custom"
            })

        tmdb_ids = [int(m["id"]) for m in tmdb_recommendations if isinstance(m, dict) and "id" in m]
        media_map = fetch_tmdb_media_bulk(tmdb_ids)

        for movie in recommendations:
            if not isinstance(movie, dict) or "id" not in movie:
                continue

            if movie.get("source") == "custom":
                continue

            tid = int(movie["id"])
            media = media_map.get(tid, {})
            if media.get("poster"):
                movie["poster"] = media["poster"]
            movie["trailer_key"] = media.get("trailer_key", "")

        clean_recommendations = [
            {k: v for k, v in movie.items() if k != "source"}
            for movie in recommendations
        ]

        return jsonify({
            "success": True,
            "count": len(clean_recommendations),
            "recommendations": clean_recommendations
        })

    except Exception as e:

        print("Recommendation Error:", e)

        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


# HELPER FUNCTION
# =====================================================

def ensure_movie_in_db(cursor, movie_id, extra_data=None):
    """
    Ensure the movie exists in the `movies` SQL table so that JOIN queries
    for watchlist, favorites, watched, and reviews succeed.
    """
    try:
        m_id = int(movie_id)
    except (ValueError, TypeError):
        return

    cursor.execute("SELECT 1 FROM movies WHERE id = %s LIMIT 1", (m_id,))
    if cursor.fetchone():
        return

    title = ""
    rating = 0.0
    genre = ""
    language = ""
    popularity = 0.0
    description = ""
    poster = ""
    year = None

    if extra_data and isinstance(extra_data, dict):
        title = str(extra_data.get("title", "")).strip()[:255]
        poster = str(extra_data.get("poster", "")).strip()
        genre = str(extra_data.get("genre", "") or extra_data.get("genres", "")).strip()[:100]
        language = str(extra_data.get("language", "")).strip()[:50]
        description = str(extra_data.get("description", "") or extra_data.get("overview", "")).strip()
        try:
            rating = float(extra_data.get("rating") or extra_data.get("vote_average") or 0)
        except (ValueError, TypeError):
            rating = 0.0
        try:
            y_str = str(extra_data.get("year", "") or extra_data.get("release_date", "")).strip()[:4]
            year = int(y_str) if y_str.isdigit() else None
        except (ValueError, TypeError):
            year = None

    if not title and hasattr(recommender, "df") and recommender.df is not None:
        try:
            match = recommender.df[recommender.df["id"].astype(str) == str(m_id)]
            if not match.empty:
                movie = match.iloc[0].to_dict()
                title = str(movie.get("title", ""))[:255]
                rating = float(movie.get("vote_average", 0) or 0)
                genre = str(movie.get("genres", ""))[:100]
                language = format_language(str(movie.get("original_language", "")))[:50]
                popularity = float(movie.get("popularity", 0) or 0)
                description = str(movie.get("overview", ""))
                rel_date = str(movie.get("release_date", "") or "")
                year = int(rel_date[:4]) if rel_date[:4].isdigit() else None
                if not poster:
                    poster = str(movie.get("poster", "") or "")
        except Exception as e:
            print("Error finding movie in recommender.df:", e)

    if not title:
        title = f"Movie #{m_id}"

    if not poster:
        try:
            media = fetch_tmdb_media(m_id)
            poster = media.get("poster", "")
        except Exception:
            pass

    try:
        cursor.execute("""
            INSERT INTO movies
                (id, title, rating, genre, year, language, popularity, description, poster)
            VALUES
                (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                title = VALUES(title),
                poster = IF(VALUES(poster) != '', VALUES(poster), poster)
        """, (
            m_id, title, rating, genre, year, language, popularity, description, poster
        ))
    except Exception as e:
        print("Error ensuring movie in db:", e)


def _add_to_table(table_name):
    """
    Generic helper to add a movie to:
    - watchlist
    - favorites
    - watched
    """

    data = request.get_json(silent=True) or request.form

    movie_id = data.get("movie_id")

    if not movie_id:
        return jsonify({
            "success": False,
            "message": "movie_id is required."
        }), 400

    conn = get_connection()
    cursor = conn.cursor()

    try:

        user_id = current_user_id()
        ensure_movie_in_db(cursor, movie_id, data)

        cursor.execute(f"""
            SELECT 1
            FROM {table_name}
            WHERE user_id = %s AND movie_id = %s
            LIMIT 1
        """, (user_id, movie_id))
        existing = cursor.fetchone()

        if existing:
            created = False
        else:
            cursor.execute(f"""
                INSERT INTO {table_name} (user_id, movie_id)
                VALUES (%s, %s)
            """, (
                user_id,
                movie_id
            ))
            conn.commit()
            created = cursor.rowcount > 0

    except Exception as e:

        conn.rollback()

        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

    finally:

        cursor.close()
        conn.close()

    return jsonify({
        "success": True,
        "message": "Movie added successfully.",
        "created": created
    })


def _remove_from_table(table_name):
    data = request.get_json(silent=True) or request.form
    movie_id = data.get("movie_id")

    if not movie_id:
        return jsonify({
            "success": False,
            "message": "movie_id is required."
        }), 400

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(f"""
            DELETE FROM {table_name}
            WHERE user_id = %s AND movie_id = %s
        """, (
            current_user_id(),
            movie_id
        ))

        conn.commit()

        if cursor.rowcount == 0:
            return jsonify({
                "success": False,
                "message": "Movie not found in your list."
            }), 404

    except Exception as e:
        conn.rollback()
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

    finally:
        cursor.close()
        conn.close()

    return jsonify({
        "success": True,
        "message": "Movie removed successfully."
    })


# =====================================================
# WATCHLIST
# =====================================================

@app.route("/api/watchlist", methods=["POST"])
@login_required
def add_watchlist():
    return _add_to_table("watchlist")


@app.route("/api/watchlist/remove", methods=["POST"])
@login_required
def remove_watchlist():
    movie_id = request.json.get("movie_id") if request.is_json else request.form.get("movie_id")

    if not movie_id:
        return jsonify({
            "success": False,
            "message": "movie_id is required."
        }), 400

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute("DELETE FROM watchlist WHERE user_id = %s AND movie_id = %s", (
            current_user_id(),
            movie_id
        ))

        cursor.execute("DELETE FROM favorites WHERE user_id = %s AND movie_id = %s", (
            current_user_id(),
            movie_id
        ))

        conn.commit()

    except Exception as e:
        conn.rollback()
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

    finally:
        cursor.close()
        conn.close()

    return jsonify({
        "success": True,
        "message": "Movie removed from watchlist and favorites."
    })


# =====================================================
# FAVORITES
# =====================================================

@app.route("/api/favorites", methods=["POST"])
@login_required
def add_favorites():
    return _add_to_table("favorites")


@app.route("/api/favorites/remove", methods=["POST"])
@login_required
def remove_favorites():
    movie_id = request.json.get("movie_id") if request.is_json else request.form.get("movie_id")

    if not movie_id:
        return jsonify({
            "success": False,
            "message": "movie_id is required."
        }), 400

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute("DELETE FROM favorites WHERE user_id = %s AND movie_id = %s", (
            current_user_id(),
            movie_id
        ))

        cursor.execute("DELETE FROM watchlist WHERE user_id = %s AND movie_id = %s", (
            current_user_id(),
            movie_id
        ))

        conn.commit()

        if cursor.rowcount == 0:
            # If no favorite row was deleted, still return success if the watchlist row existed or not.
            return jsonify({
                "success": True,
                "message": "Favorite removed successfully."
            })

    except Exception as e:
        conn.rollback()
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

    finally:
        cursor.close()
        conn.close()

    return jsonify({
        "success": True,
        "message": "Favorite removed successfully."
    })


# =====================================================
# WATCHED
# =====================================================

@app.route("/api/watched", methods=["POST"])
@login_required
def add_watched():
    return _add_to_table("watched")


# =====================================================
# CREATE REVIEW
# =====================================================

@app.route("/api/movies/<int:movie_id>/reviews", methods=["GET"])
def get_movie_reviews(movie_id):

    conn = get_connection()

    if conn is None:
        return jsonify({
            "success": False,
            "message": "Database connection failed."
        }), 500

    cursor = conn.cursor(dictionary=True)

    try:

        cursor.execute("""
            SELECT
                r.id,
                r.rating,
                r.review_text,
                r.created_at,
                u.first_name,
                u.last_name
            FROM reviews r
            INNER JOIN users u ON r.user_id = u.id
            WHERE r.movie_id = %s
            AND r.status = 'Approved'
            ORDER BY r.created_at DESC
        """, (movie_id,))

        reviews = cursor.fetchall()

        cursor.execute("""
            SELECT
                COALESCE(AVG(rating), 0) AS avg_rating,
                COUNT(*) AS total
            FROM reviews
            WHERE movie_id = %s
            AND status = 'Approved'
        """, (movie_id,))

        summary = cursor.fetchone()

        # Has the logged-in user already submitted a review for this movie?
        user_has_reviewed = False

        if "user_id" in session:

            cursor.execute("""
                SELECT id FROM reviews
                WHERE movie_id = %s AND user_id = %s
            """, (movie_id, session["user_id"]))

            user_has_reviewed = cursor.fetchone() is not None

        return jsonify({
            "success": True,
            "reviews": reviews,
            "average_rating": round(float(summary["avg_rating"]), 1),
            "total_reviews": summary["total"],
            "user_has_reviewed": user_has_reviewed
        })

    finally:
        cursor.close()
        conn.close()


@app.route("/api/reviews", methods=["POST"])
@login_required
def create_review():

    data = request.get_json(silent=True) or request.form

    movie_id = data.get("movie_id")
    rating = data.get("rating")
    review_text = data.get("text")

    if not movie_id:
        return jsonify({
            "success": False,
            "message": "movie_id is required."
        }), 400

    if not rating:
        return jsonify({
            "success": False,
            "message": "rating is required."
        }), 400

    if not review_text:
        return jsonify({
            "success": False,
            "message": "review text is required."
        }), 400

    conn = get_connection()
    cursor = conn.cursor()

    try:

        cursor.execute("""
            INSERT INTO reviews
            (
                user_id,
                movie_id,
                rating,
                review_text,
                status
            )
            VALUES
            (%s,%s,%s,%s,'Pending')
        """, (
            current_user_id(),
            movie_id,
            rating,
            review_text
        ))

        conn.commit()

    except Exception as e:

        conn.rollback()

        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

    finally:

        cursor.close()
        conn.close()

    return jsonify({
        "success": True,
        "message": "Review submitted successfully."
    })


# =====================================================
# HEALTH CHECK
# =====================================================

@app.route("/api/health")
def health():

    return jsonify({
        "success": True,
        "message": "Movix API is running."
    })


# =====================================================
# RUN APPLICATION
# =====================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )