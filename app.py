
from pathlib import Path
import difflib
import joblib
import pandas as pd

from flask import Flask, render_template, request

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "netflix_titles.csv"
MODEL_PATH = BASE_DIR / "best_model.pkl"
RESULTS_PATH = BASE_DIR / "model_results.csv"

app = Flask(__name__)

FEATURES = [
    "release_year",
    "rating",
    "country",
    "listed_in",
    "director"
]


# --------------------------------------------------
# 2. LOAD DATASET AND MODEL
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# 3. DASHBOARD INFORMATION
# --------------------------------------------------

def get_dashboard_data():

    counts = df["type"].value_counts()

    distribution = {
        "Movie": int(counts.get("Movie", 0)),
        "TV Show": int(counts.get("TV Show", 0))
    }

    total = len(df)

    results = []

    if RESULTS_PATH.exists():

        results_df = pd.read_csv(RESULTS_PATH)

        results = results_df.round(4).to_dict(
            orient="records"
        )

    return distribution, total, results


# --------------------------------------------------
# 4. TITLE SEARCH
# --------------------------------------------------

def search_title(title):

    # Ignore extra spaces and letter case
    cleaned_title = title.strip().casefold()

    if not cleaned_title:
        return None, []

    matches = df[
        df["title"].fillna("").str.casefold() == cleaned_title
    ]

    if not matches.empty:
        return matches.iloc[0], []

    # Find similar title suggestions
    available_titles = df["title"].dropna().unique().tolist()

    suggestions = difflib.get_close_matches(
        title.strip(),
        available_titles,
        n=5,
        cutoff=0.55
    )

    return None, suggestions


# --------------------------------------------------
# 5. HOME PAGE AND PREDICTION
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    error = None
    suggestions = []
    searched_title = ""

    distribution, total, results = get_dashboard_data()

    if request.method == "POST":

        searched_title = request.form.get(
            "title", ""
        ).strip()

        if not searched_title:

            error = "Please enter a Netflix title."

        else:

            record, suggestions = search_title(
                searched_title
            )

            if record is None:

                error = (
                    f'"{searched_title}" was not found '
                    "in the Netflix dataset."
                )

            else:

                # Retrieve metadata from the dataset.
                # The target column 'type' is NOT used.
                sample = pd.DataFrame([{
                    feature: record[feature]
                    for feature in FEATURES
                }])

                # Make prediction using trained ML model
                predicted_type = model.predict(sample)[0]

                confidence = None

                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(sample)[0]

                    confidence = round(
                        float(max(probabilities)) * 100,
                        2
                    )

                prediction = {
                    "title": record["title"],
                    "type": predicted_type,
                    "release_year": record["release_year"],
                    "rating": record["rating"],
                    "country": record["country"],
                    "genre": record["listed_in"],
                    "director": record["director"],
                    "confidence": confidence
                }

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        suggestions=suggestions,
        searched_title=searched_title,
        distribution=distribution,
        total=total,
        results=results
    )


# --------------------------------------------------
# 6. RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        port=5002
    )
