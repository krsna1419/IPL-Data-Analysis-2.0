import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
import os

from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="IPL Data Analysis 2.0",
    page_icon="🏏",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

html, body, [class*="css"]{
    background-color:#050816;
    color:white;
    font-family:'Segoe UI';
}

section[data-testid="stSidebar"]{
    background: linear-gradient(180deg,#020024,#090979,#00d4ff);
}

h1,h2,h3,h4,h5,h6{
    color:white !important;
}

.metric-card{
    background:#111827;
    padding:20px;
    border-radius:18px;
    text-align:center;
    box-shadow:0px 0px 15px rgba(0,212,255,0.3);
}

.hero{
    background: linear-gradient(90deg,#ff512f,#dd2476,#1e3c72);
    padding:40px;
    border-radius:25px;
    text-align:center;
    box-shadow:0px 0px 30px rgba(255,0,150,0.4);
}

.success-box{
    background:#0b3d2e;
    padding:18px;
    border-radius:15px;
    color:#4ade80;
    font-size:22px;
}

.card{
    background:#111827;
    padding:20px;
    border-radius:20px;
    margin-bottom:20px;
    text-align:center;
    box-shadow:0px 0px 15px rgba(255,255,255,0.05);
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD DATA
# =========================================================

matches = pd.read_csv("data/matches.csv")
deliveries = pd.read_csv("data/deliveries.csv")

matches.columns = matches.columns.str.strip()
deliveries.columns = deliveries.columns.str.strip()

# =========================================================
# COLUMN DETECTION
# =========================================================

if "batter_name" in deliveries.columns:
    batter_col = "batter_name"

elif "batsman" in deliveries.columns:
    batter_col = "batsman"

else:
    batter_col = None

# =========================================================
# TEAM NAME STANDARDIZATION
# =========================================================

team_name_map = {

    "Delhi Daredevils": "Delhi Capitals",

    "Kings XI Punjab": "Punjab Kings",

    "Royal Challengers Bangalore":
        "Royal Challengers Bengaluru",

    "Rising Pune Supergiant":
        "Rising Pune Supergiants"
}

matches.replace(team_name_map, inplace=True)
deliveries.replace(team_name_map, inplace=True)

# =========================================================
# REMOVE UNUSED TEAMS
# =========================================================

ignore_teams = [

    "Deccan Chargers",
    "Pune Warriors",
    "Kochi Tuskers Kerala",
    "Gujarat Lions",
    "Rising Pune Supergiants"

]

# =========================================================
# TEAM LIST
# =========================================================

teams = sorted(

    list(

        set(matches["team1"])
        |
        set(matches["team2"])

    )

)

teams = [

    t for t in teams
    if t not in ignore_teams

]

# =========================================================
# TEAM LOGOS
# =========================================================

TEAM_LOGOS = {

    "Chennai Super Kings": "csk.png",

    "Mumbai Indians": "mi.png",

    "Royal Challengers Bengaluru": "rcb.png",

    "Kolkata Knight Riders": "kkr.png",

    "Delhi Capitals": "dc.png",

    "Punjab Kings": "pbks.png",

    "Rajasthan Royals": "rr.png",

    "Sunrisers Hyderabad": "srh.png",

    "Lucknow Super Giants": "lsg.png",

    "Gujarat Titans": "gt.png"

}

# =========================================================
# SEASONS
# =========================================================

if "season" in matches.columns:

    seasons = sorted(
        matches["season"].dropna().unique()
    )

else:

    seasons = []

# =========================================================
# LOAD MODEL
# =========================================================

model = None

if os.path.exists("models/ipl_model.pkl"):

    with open("models/ipl_model.pkl", "rb") as file:
        model = pickle.load(file)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🏏 IPL Dashboard")

selected_season = st.sidebar.selectbox(
    "📅 Select Season",
    seasons
)

selected = st.sidebar.radio(
    "📌 Navigation",
    [
        "Home",
        "Team Analysis",
        "Team Insights",
        "Player Analysis",
        "Player Search",
        "Player Comparison",
        "Head To Head",
        "Venue Analysis",
        "Points Table",
        "Match Prediction"
    ]
)

# =========================================================
# FILTER SEASON
# =========================================================

if "season" in matches.columns:

    season_matches = matches[
        matches["season"] == selected_season
    ]

else:

    season_matches = matches.copy()

# =========================================================
# HOME PAGE
# =========================================================

if selected == "Home":

    st.markdown("""
    <div class='hero'>
        <h1>🏏 IPL Data Analysis 2.0</h1>
        <h2>AI Powered Cricket Analytics Dashboard</h2>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("""
    <div class='success-box'>
        🔴 LIVE IPL Analytics Dashboard Loaded Successfully
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.markdown(f"""
        <div class='metric-card'>
            <h3>Total Matches</h3>
            <h1>{matches.shape[0]}</h1>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown(f"""
        <div class='metric-card'>
            <h3>Total Teams</h3>
            <h1>{len(teams)}</h1>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        if batter_col:
            players = deliveries[batter_col].nunique()
        else:
            players = 0

        st.markdown(f"""
        <div class='metric-card'>
            <h3>Total Players</h3>
            <h1>{players}</h1>
        </div>
        """, unsafe_allow_html=True)

    with col4:

        total_runs = deliveries["batsman_run"].sum()

        st.markdown(f"""
        <div class='metric-card'>
            <h3>Total Runs</h3>
            <h1>{total_runs}</h1>
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# TEAM ANALYSIS
# =========================================================

elif selected == "Team Analysis":

    st.markdown("## 🏏 IPL Teams")

    cols = st.columns(4)

    for i, team in enumerate(teams):

        with cols[i % 4]:

            st.markdown("<div class='card'>", unsafe_allow_html=True)

            logo = TEAM_LOGOS.get(team)

            if logo:

                path = f"assets/team_logos/{logo}"

                if os.path.exists(path):

                    st.image(path, width=140)

            st.markdown(
                f"<h3>{team}</h3>",
                unsafe_allow_html=True
            )

            matches_played = matches[
                (matches["team1"] == team)
                |
                (matches["team2"] == team)
            ].shape[0]

            wins = matches[
                matches["winner"] == team
            ].shape[0]

            win_percent = round(
                (wins / matches_played) * 100,
                1
            ) if matches_played > 0 else 0

            st.markdown(f"""
            <p>Matches : {matches_played}</p>
            <p>Wins : {wins}</p>
            <p>Win % : {win_percent}</p>
            """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# TEAM INSIGHTS
# =========================================================

elif selected == "Team Insights":

    st.markdown("## 📊 Team Insights")

    wins = matches["winner"].value_counts().head(10)

    fig = px.bar(
        x=wins.index,
        y=wins.values,
        color=wins.values,
        text=wins.values,
        title="Top Winning Teams"
    )

    fig.update_layout(
        paper_bgcolor="#050816",
        plot_bgcolor="#111827",
        font_color="white"
    )

    st.plotly_chart(fig, width="stretch")

# =========================================================
# PLAYER ANALYSIS
# =========================================================

elif selected == "Player Analysis":

    st.markdown("## 👤 Player Analysis")

    top_runs = (
        deliveries.groupby(batter_col)["batsman_run"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    fig = px.bar(
        x=top_runs.index,
        y=top_runs.values,
        color=top_runs.values,
        text=top_runs.values,
        title="Top Run Scorers"
    )

    fig.update_layout(
        paper_bgcolor="#050816",
        plot_bgcolor="#111827",
        font_color="white"
    )

    st.plotly_chart(fig, width="stretch")

    st.markdown("## 🟠 Orange Cap Leaders")

    orange_cap = (
        deliveries.groupby(batter_col)["batsman_run"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    orange_cap.columns = ["Player", "Runs"]

    st.dataframe(
        orange_cap,
        width="stretch"
    )

    st.markdown("## 🟣 Purple Cap Leaders")

    bowler_col = None

    for col in ["bowler", "bowler_name"]:

        if col in deliveries.columns:
            bowler_col = col
            break

    if bowler_col:

        if "is_wicket" in deliveries.columns:

            wickets_df = deliveries[
                deliveries["is_wicket"] == 1
            ]

        else:

            wickets_df = deliveries.copy()

        purple_cap = (
            wickets_df.groupby(bowler_col)
            .size()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        purple_cap.columns = [
            "Bowler",
            "Wickets"
        ]

        st.dataframe(
            purple_cap,
            width="stretch"
        )

# =========================================================
# PLAYER SEARCH
# =========================================================

elif selected == "Player Search":

    st.markdown("## 🔍 Player Search")

    players = sorted(
        deliveries[batter_col]
        .dropna()
        .unique()
    )

    player = st.selectbox(
        "Select Player",
        players
    )

    player_df = deliveries[
        deliveries[batter_col] == player
    ]

    total_runs = player_df["batsman_run"].sum()

    balls = player_df.shape[0]

    strike_rate = round(
        (total_runs / balls) * 100,
        2
    )

    fours = len(
        player_df[player_df["batsman_run"] == 4]
    )

    sixes = len(
        player_df[player_df["batsman_run"] == 6]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Runs", total_runs)
    c2.metric("Balls", balls)
    c3.metric("Strike Rate", strike_rate)
    c4.metric("Sixes", sixes)

# =========================================================
# PLAYER COMPARISON
# =========================================================

elif selected == "Player Comparison":

    st.markdown("## ⚔️ Player Comparison")

    players = sorted(
        deliveries[batter_col]
        .dropna()
        .unique()
    )

    p1 = st.selectbox("Player 1", players)
    p2 = st.selectbox("Player 2", players)

    runs1 = deliveries[
        deliveries[batter_col] == p1
    ]["batsman_run"].sum()

    runs2 = deliveries[
        deliveries[batter_col] == p2
    ]["batsman_run"].sum()

    compare_df = pd.DataFrame({

        "Player": [p1, p2],
        "Runs": [runs1, runs2]

    })

    fig = px.bar(
        compare_df,
        x="Player",
        y="Runs",
        color="Player",
        text="Runs"
    )

    fig.update_layout(
        paper_bgcolor="#050816",
        plot_bgcolor="#111827",
        font_color="white"
    )

    st.plotly_chart(fig, width="stretch")

# =========================================================
# HEAD TO HEAD
# =========================================================

elif selected == "Head To Head":

    st.markdown("## ⚔️ Head To Head")

    team1 = st.selectbox("Team 1", teams)
    team2 = st.selectbox("Team 2", teams)

    h2h = matches[
        (
            (matches["team1"] == team1)
            &
            (matches["team2"] == team2)
        )
        |
        (
            (matches["team1"] == team2)
            &
            (matches["team2"] == team1)
        )
    ]

    wins = h2h["winner"].value_counts()

    st.dataframe(
        wins.reset_index(),
        width="stretch"
    )

# =========================================================
# VENUE ANALYSIS
# =========================================================

elif selected == "Venue Analysis":

    st.markdown("## 🏟️ Venue Analysis")

    venue_col = None

    possible_venue_cols = [
        "venue",
        "city",
        "ground",
        "location"
    ]

    for col in possible_venue_cols:

        if col in matches.columns:
            venue_col = col
            break

    if venue_col:

        venue_data = (
            matches[venue_col]
            .dropna()
            .value_counts()
            .head(10)
        )

        fig = px.bar(
            x=venue_data.index,
            y=venue_data.values,
            color=venue_data.values,
            text=venue_data.values,
            title=f"Top IPL {venue_col.title()} Analysis"
        )

        fig.update_layout(
            paper_bgcolor="#050816",
            plot_bgcolor="#111827",
            font_color="white"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        venue_df = pd.DataFrame({

            venue_col.title(): venue_data.index,
            "Matches": venue_data.values

        })

        st.dataframe(
            venue_df,
            width="stretch"
        )

# =========================================================
# POINTS TABLE
# =========================================================

elif selected == "Points Table":

    st.markdown("## 📋 IPL Points Table")

    points_data = []

    for team in teams:

        matches_played = matches[
            (
                matches["team1"] == team
            )
            |
            (
                matches["team2"] == team
            )
        ].shape[0]

        wins = matches[
            matches["winner"] == team
        ].shape[0]

        losses = matches_played - wins

        points = wins * 2

        win_percent = round(
            (wins / matches_played) * 100,
            2
        ) if matches_played > 0 else 0

        points_data.append({

            "Team": team,
            "Matches": matches_played,
            "Wins": wins,
            "Losses": losses,
            "Points": points,
            "Win %": win_percent

        })

    points_df = pd.DataFrame(points_data)

    points_df = points_df.sort_values(
        by=["Points", "Win %"],
        ascending=False
    )

    points_df.index = np.arange(
        1,
        len(points_df) + 1
    )

    st.dataframe(
        points_df,
        width="stretch"
    )

    fig = px.bar(
        points_df,
        x="Team",
        y="Points",
        color="Points",
        text="Points",
        title="IPL Points Table"
    )

    fig.update_layout(
        paper_bgcolor="#050816",
        plot_bgcolor="#111827",
        font_color="white"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

# =========================================================
# MATCH PREDICTION
# =========================================================

elif selected == "Match Prediction":

    st.markdown("## 🏆 AI Match Prediction")

    col1, col2 = st.columns(2)

    with col1:

        team1 = st.selectbox(
            "Team 1",
            teams
        )

    with col2:

        team2 = st.selectbox(
            "Team 2",
            teams
        )

    cities = sorted(
        matches["city"]
        .dropna()
        .unique()
    )

    city = st.selectbox(
        "Match City",
        cities
    )

    toss_winner = st.selectbox(
        "Toss Winner",
        [team1, team2]
    )

    toss_decision = st.selectbox(
        "Toss Decision",
        ["bat", "field"]
    )

    c3, c4 = st.columns(2)

    with c3:

        logo1 = TEAM_LOGOS.get(team1)

        if logo1:

            path1 = f"assets/team_logos/{logo1}"

            if os.path.exists(path1):

                st.image(path1, width=160)

    with c4:

        logo2 = TEAM_LOGOS.get(team2)

        if logo2:

            path2 = f"assets/team_logos/{logo2}"

            if os.path.exists(path2):

                st.image(path2, width=160)

    if st.button("Predict Winner"):

        if model is not None:

            input_df = pd.DataFrame({

                "team1": [team1],
                "team2": [team2],
                "city": [city]

            })

            prediction = model.predict(
                input_df
            )[0]

            probabilities = model.predict_proba(
                input_df
            )[0]

            confidence = round(
                np.max(probabilities) * 100,
                2
            )

            st.success(
                f"🏆 Predicted Winner: {prediction}"
            )

            st.info(
                f"🎯 Prediction Confidence: {confidence}%"
            )

            prob_df = pd.DataFrame({

                "Team": model.classes_,
                "Winning Probability": probabilities * 100

            })

            fig = px.bar(

                prob_df,
                x="Team",
                y="Winning Probability",
                color="Winning Probability",
                text="Winning Probability",
                title="Win Probability"

            )

            fig.update_layout(

                paper_bgcolor="#050816",
                plot_bgcolor="#111827",
                font_color="white"

            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        else:

            st.error(
                "Model file not found."
            )