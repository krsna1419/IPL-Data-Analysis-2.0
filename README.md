🏏 IPL Data Analysis 2.0
An interactive IPL dashboard for exploring team results, player performances and match data — with a machine-learning feature that estimates a match winner.


🌐 Live dashboard: Open IPL Data Analysis 2.0

💡 What is this project?

IPL data can be difficult to explore in raw spreadsheets. This project brings match information and ball-by-ball records into one web dashboard, where you can browse statistics using charts, tables and simple controls—without writing code.

You can look up a batter, compare two players, check how teams have performed against each other, or explore match totals by venue. The app also includes a machine-learning model that uses historical match results to estimate which team may win a selected matchup.

This is an educational analytics project. It uses the data files included in the repository; it does not show live scores.


✨ What can you do?

Home: Get a quick overview of matches, teams, players and runs in the dataset.
Team Analysis: View team cards with matches played, wins and win percentage.
Team Insights: Compare teams by their historical number of wins.
Player Analysis: Explore top run scorers and wicket-leader tables. “Orange Cap” and “Purple Cap” here refer to leaderboard-style summaries from the included data.
Player Search: Find a batter and view runs, balls, strike rate and sixes.
Player Comparison: Compare the total runs of two batters.
Head To Head: See the recorded wins for two selected teams when they played each other.
Venue Analysis: Explore the cities or grounds with the most matches.
Points Table: Compare teams using matches, wins, losses, points and win percentage.
Match Prediction: Select two teams and a city to view the model's estimated winner and probability chart.


🔄 How it works

The app loads match-level and ball-by-ball records from CSV files.
Python and Pandas prepare and summarize the data for each dashboard section.
Streamlit displays the results as interactive controls, charts and tables.
For a prediction, a saved Scikit-learn model uses the selected teams and city to estimate the winner.


🤖 About the prediction model


The project includes a Random Forest classification model. Its training script, models/predictor.py, reads the historical match data, prepares the team and city fields, trains the model and saves it as models/ipl_model.pkl. The dashboard loads this saved model when it starts.

Important: The prediction uses the two team names and city. Toss choices are displayed in the app but are not currently passed to the model. The probability chart shows model estimates, not guaranteed outcomes or a verified measure of accuracy.


📁 Data and project files

data/matches.csv — match-level information, such as season, teams, city and winner.
data/deliveries.csv — ball-by-ball information, such as batter, bowler and runs.
app.py — the Streamlit dashboard.
models/predictor.py — script for training and saving the prediction model.
models/ipl_model.pkl — saved model used for predictions.
assets/team_logos/ — team logo images shown in the dashboard.
requirements.txt — Python packages required to run the project.


🛠️ Built with

Python · Streamlit · Pandas · NumPy · Plotly · Scikit-learn
ℹ️ Notes
The dashboard analyzes the historical data stored in the repository; it does not connect to a live IPL data feed.
The season selector is available, but the selected season is not currently applied consistently across every dashboard section.
Some statistics are simplified summaries of the provided data and may differ from official IPL calculations.
