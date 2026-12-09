# Champion Recommender for League of Legends

*Part of my [Computational Machine Learning portfolio](../../README.md).*

## Introduction

I have played League of Legends (LoL) for a long time, but the game gets pretty repetitive since I only play the champions that I am used to and know I can perform well on. This project started from one question: **"How can I find new champions to play that I might be good at?"**

LoL is a multiplayer online battle arena game by Riot Games. In its main mode, Summoner's Rift, two teams of five players battle each other, with each person controlling a champion with its own abilities and play style. There are 172 champions in this dataset, but a typical player has played only 9 of them, so most players only ever see a small slice of the game.

To answer the question, I built two recommender systems using SVD (Singular Value Decomposition). Both suggest champions that a player has not played yet:

- **Preference-based:** champions the player would likely *enjoy*, based on how many games they play on each champion.
- **Performance-based:** champions the player would likely *perform well* on, based on in-game performance scores.

I kept the two separate because enjoying a champion is not always the same as performing well on it.

## Dataset

The data comes from [Kaggle: League of Legends (LoL) Matches Patch 25.19+](https://www.kaggle.com/datasets/nathansmallcalder/lol-match-history-and-summoner-data-80k-matches/data?select=SummonerMatchTbl.csv). I downloaded the raw tables and filtered them to keep only Summoner's Rift games longer than 300 seconds from the NA and KR servers, and only players with at least 10 games. Then I joined the player, match, champion, and per-game stats into one table with one row per player per game, and summarized it into two files:

- [player_champ.csv](data/player_champ.csv): counts how many games each player played on each champion, as a measure of preference
- [pc_perf.csv](data/pc_perf.csv): scored each game by combining and averaging metrics such as KDA, gold, damage, CS, and vision score per minute to compute the performance score, which are then averaged for each player-champion group

After filtering, the data covers **7,668 players** and **172 champions** (134,920 player-games). Only about **5%** of player–champion pairs have been played: the median player has played 9 champions over 19 games. So most of each matrix describes champions a player has *never* played, which shapes the choices in the Methods section below.

The raw Kaggle files (about 140 MB) are not included in this repository. [data/README.md](data/README.md) explains how to download them and rebuild both CSV files with [prepare_data.py](prepare_data.py).

## Methods

*For how SVD itself works, see my [SVD notes](../../topics/SVD/notes.md).*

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

## Results

I randomly selected two player IDs, and the table below displays the output of the current recommender systems:

| Player | Most Played | Preference Recommendations | Performance Recommendations |
| --- | --- | --- | --- |
| 6244 | Soraka (7), Diana (5), Ivern (3) | Lee Sin, Viego, Jarvan IV | Jhin, Caitlyn, Yone |
| 2483 | Yone (7), Ekko (4), Twisted Fate (2) | Zed, Sylas, Akali | Yunara, Miss Fortune, Aphelios |

The preference recommendations match the players' roles; player 6244 player Diana and Ivern, which are jungle champions, and the preference recommendations reflect that by recommending three jungle champions, even though the roles were never specified anywhere. It seems like SVD picks up information about roles based on the play counts.

The performance recommendations, however, recommends ADC champions for both players. However, we can see that neither of the two players play the ADC role. This could be because I recommend champions that the user has not played — but these recommendations feel somewhat random in a way that the positions/roles are completely different. 


## Limitations

- Unplayed champions are considered as "average" in the performance matrix, meaning that they are filled with 0. This is because we cannot determine if the player is good at certain champions or not, if they have not played the champion. Each player has tried only a few champions, which makes about 95% of the matrix blank (median of 9 champions of 172).
- The number of games for player-champion pairs is low, being roughly 3 games or fewer for most of the players in the dataset. A performance score from one game says more about that specific game than about the player; but, in the recommender system, it is weighted the same as a performance score over 20 games.
- All statistics are weighed equally in the performance score, when metrics are combined to find one performance score for each player-champion pair. This recommender system also doesn't take positions within the game into account, while vision score matters more for supports and CS for carries. This explains why the recommendations based on performance seem to be a little off from the users' tendencies.

## Next Steps

- Weigh the scores from fewer games less
- Filter recommendations by role/position
- Combine the two metrics; preference and performance
- Only learn from champions that were actually played by the user

## Project Structure

- [recommender.py](recommender.py): builds the player × champion matrices, runs SVD, and makes recommendations
- [test_recommender.py](test_recommender.py): unit tests (pytest)
- [prepare_data.py](prepare_data.py): rebuilds the two CSV files from the raw Kaggle data
- [data/](data/): the two processed CSV files, plus [how to get the raw data](data/README.md)
- [notebooks/](notebooks/): data exploration and recommender development
- [plots/](plots/): figures used in this README


To rebuild the data from the raw Kaggle files, see [data/README.md](data/README.md).

## References 

- [Recommendation System with SVD](https://jaketae.github.io/study/svd/)
- [Geeks for Geeks - SVD in Recommendation Systems](https://www.geeksforgeeks.org/machine-learning/svd-in-recommendation-systems/)
- [Medium - Scree Plot](https://sanchitamangale12.medium.com/scree-plot-733ed72c8608)
- [Predicting the outcome of a League of Legends game based on Champion-Player Experience](https://github.com/reneleogp/ML-Prediction-LoL/tree/master)
- Notes from MTH261: Computational Linear Algebra