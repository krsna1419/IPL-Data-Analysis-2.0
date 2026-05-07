import pandas as pd
import os
import pickle

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

# =========================================================
# PROJECT ROOT
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# =========================================================
# DATA PATH
# =========================================================

matches_path = os.path.join(
    BASE_DIR,
    "data",
    "matches.csv"
)

# =========================================================
# MODEL SAVE PATH
# =========================================================

model_dir = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(model_dir, exist_ok=True)

model_path = os.path.join(
    model_dir,
    "ipl_model.pkl"
)

# =========================================================
# LOAD DATA
# =========================================================

matches = pd.read_csv(matches_path)

# =========================================================
# CLEAN COLUMNS
# =========================================================

matches.columns = matches.columns.str.strip()

# =========================================================
# TEAM NAME CLEANING
# =========================================================

team_replacements = {

    "Delhi Daredevils": "Delhi Capitals",

    "Kings XI Punjab": "Punjab Kings",

    "Royal Challengers Bangalore":
        "Royal Challengers Bengaluru",

    "Rising Pune Supergiant":
        "Rising Pune Supergiants"
}

matches.replace(team_replacements, inplace=True)

# =========================================================
# REQUIRED COLUMNS
# =========================================================

required_cols = [
    "team1",
    "team2",
    "city",
    "winner"
]

# =========================================================
# FILTER DATA
# =========================================================

data = matches[required_cols].dropna()

# =========================================================
# REMOVE INVALID WINNERS
# =========================================================

data = data[
    data["winner"].isin(
        pd.concat([
            data["team1"],
            data["team2"]
        ]).unique()
    )
]

# =========================================================
# FEATURES
# =========================================================

X = data.drop("winner", axis=1)

y = data["winner"]

# =========================================================
# COLUMN TRANSFORMER
# =========================================================

trf = ColumnTransformer(

    transformers=[

        (
            "trf",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            ["team1", "team2", "city"]
        )

    ]

)

# =========================================================
# RANDOM FOREST MODEL
# =========================================================

model = RandomForestClassifier(

    n_estimators=300,
    max_depth=12,
    random_state=42

)

# =========================================================
# PIPELINE
# =========================================================

pipe = Pipeline([

    ("step1", trf),

    ("step2", model)

])

# =========================================================
# TRAIN MODEL
# =========================================================

pipe.fit(X, y)

# =========================================================
# SAVE MODEL
# =========================================================

with open(model_path, "wb") as f:

    pickle.dump(pipe, f)

# =========================================================
# SUCCESS MESSAGE
# =========================================================

print("✅ IPL ML Model Trained Successfully")

print(f"✅ Model saved at: {model_path}")