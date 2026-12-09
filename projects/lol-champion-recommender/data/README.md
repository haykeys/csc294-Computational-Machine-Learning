# Data

## Processed files (included in this repo)

Both files have one row per player–champion pair: 66,270 rows covering 7,668 players and 172 champions.

| File | Columns |
|------|---------|
| [player_champ.csv](player_champ.csv) | `SummonerFk` (player ID), `ChampionFk` (champion ID), `ChampionName`, `games` (games played), `wins` |
| [pc_perf.csv](pc_perf.csv) | the same columns, plus `performance`: the player's average per-game performance score on that champion (0 = an average game on that champion) |

## Rebuilding them from raw data

The raw data is the [League of Legends match history dataset on Kaggle](https://www.kaggle.com/datasets/nathansmallcalder/lol-match-history-and-summoner-data-80k-matches). (not included in this repository)

1. **Download the dataset** from the Kaggle page linked above.

2. **You will need the four following .csv files:** 

   | File | Contents |
   |------|----------|
   | `SummonerMatchTbl.csv` | which player played which champion in which match |
   | `MatchTbl.csv` | match ID, patch, queue type, and game length |
   | `MatchStatsTbl.csv` | each player's stats in each game (kills, deaths, assists, gold, damage, CS, vision score, win, …) |
   | `ChampionTbl.csv` | champion IDs and names |

   The download also contains `ItemTbl.csv`, `RankTbl.csv`, and `TeamMatchTbl.csv`. This project does not use them.

3. **Run the script** from the project folder:

   ```bash
   python prepare_data.py
   ```

   It overwrites `player_champ.csv` and `pc_perf.csv` in this folder. 

## What `prepare_data.py` does

1. **Filters matches** to Summoner's Rift games (queue type = CLASSIC) longer than 300 seconds (to filter out remakes, which occurs when at least one player fails to load into the game) on the KR and NA servers, and drops matches with missing values.
2. **Joins** matches with players and champion names, removes rows where a player appears twice in the same match, and keeps players with at least 10 games.
3. **Adds per-game stats:** KDA, computed as (kills + assists) / deaths with deaths counted as at least 1, plus gold, damage, CS, and vision score per minute. These metrics are commonly used to determine a user's performance, outside of this project.
4. **Scores each game:** each of the five stats is turned into a z-score within its champion, so a game is compared only with other games on the same champion, and the five z-scores are averaged.
5. **Groups by player and champion** to count games and wins, and to average the performance score.
