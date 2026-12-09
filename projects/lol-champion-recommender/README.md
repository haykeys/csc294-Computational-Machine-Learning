# Champion Recommender for League of Legends

## Repository Contents

- [recommender.py](recommender.py)
- [test_recommender.py](test_recommender.py)
- [data](data/)
  - raw data — not included
  - [player_champ.csv](data/player_champ.csv): counts how many games each player played on each champion, as a measure of preference
  - [pc_perf.csv](data/pc_perf.csv): scored each game by combining and averaging metrics such as KDA, gold, damage, CS, and vision score per minute to compute the performance score, which are then averaged for each player-champion group. 
- [notebooks](notebooks/)


## Introduction

League of Legends (LoL) is a multiplayer online battle arena video game by Riot Games. In the game's main mode, Summoner's Rift, two teams of five players battle in a PVP (player-versus-player) combat, with each person controlling a champion with its unique abilities and styles. This project explores player-champion data in Summoner's Rift, focusing on preference (based on the number of games played with each champion) and performance scores. The recommender system, built using SVD (Singular Value Decomposition), recommends three champions that the user has not played before as well as the two factors discussed above. 

I selected this topic and dataset because I have played LoL for a long time — but the game gets pretty repetitive since I only play the champions that I am used to and I know that I can perform well on. The main question that I wanted to address is as follows: "How can I find new champions to play, that I might be good at?". I split the recommender system into two — preference-based and performance-based. This is because having preference towards certain champions is not always equivalent to performing well every game. 

## Dataset

[Kaggle: League of Legends (LoL) Matches Patch 25.19+](https://www.kaggle.com/datasets/nathansmallcalder/lol-match-history-and-summoner-data-80k-matches/data?select=SummonerMatchTbl.csv)

The datasets I used in this project are scraped from the Kaggle page linked above. I filtered the dataset to only keep Summoner's Rift games longer than 300 seconds from NA and KR servers, keeping players with at least 10 games. Then I joined the player, match, champion, and per-game stats into one table with one row per player per game, leading to the two csv files described above.

## Methods

I built the data as matrices — rows for players, and columns for champions, with each user as an observation. The two matrices that I built are: one for the number of games played on each champion, with 0 representing unplayed, and the other for performance on each champion, computed by combining factors like KDA (ratio of kills, deaths, and assists), CS, gold, vision score, etc, per minute. This also takes into account the different playing styles of different roles, and computes the z-score within each champion. In the performance matrix, `NaN` represents unplayed.

Then I pre-processed the preference matrix, because the number of games played (which is the variable of interest) were skewed (visualized below). I rescaled the data to a logarithmic scale to address the skewed play counts, and normalized by subtracting each player's own average to put them on a comparable scale. This way, "one-tricks" which is a term used for users that only play one champion repeatedly, would not dominate the dataset.

![games histogram](plots/games_histogram.png)
*This histogram demonstrates the distribution of the number of games played — we can observe that the plot is right skewed.*

I chose k-values based on the scree plots and the elbows that I observed from them. I picked values that I thought were roughly in the elbow: $k=8$ for the preference-based system, and $k=11$ for the performance-based system. Below are scree plots for the preference-based system and performance-based system, respectively:

![Preference-based](plots/preference_scree.png)
![Performance-based](plots/performance_scree.png)

For each user selected, the recommender systems select three new recommendations (for both preference and performance based systems). This steps for doing so are as follows:

1. The system takes the player's row from the reconstructed version of the matrix after SVD.
2. Set all the previously played champions as `-inf` so that they are not ranked (basically we are shoving them out of the way so they are never even considered as options when recommending champions).
3. Sort the list of champions in a descending order, and pull the top 3 to output as result.

## References 

- [Recommendation System with SVD](https://jaketae.github.io/study/svd/)
- [Geeks for Geeks - SVD in Recommendation Systems](https://www.geeksforgeeks.org/machine-learning/svd-in-recommendation-systems/)
- [Medium - Scree Plot](https://sanchitamangale12.medium.com/scree-plot-733ed72c8608)
- [Predicting the outcome of a League of Legends game based on Champion-Player Experience](https://github.com/reneleogp/ML-Prediction-LoL/tree/master)
- Notes from MTH261: Computational Linear Algebra