""" Rebuilds data/player_champ.csv and data/pc_perf.csv from the raw Kaggle tables.

Usage:
    python prepare_data.py                      # reads data/raw/, writes data/
    python prepare_data.py --raw-dir PATH       # raw files somewhere else

See data/README.md for where to download the raw files.
"""
from pathlib import Path
import argparse
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

RAW_FILES = ["SummonerMatchTbl.csv", "MatchStatsTbl.csv", "MatchTbl.csv", "ChampionTbl.csv"]

# Per-minute stats that are averaged into each game's performance score
METRICS = ["kda", "gold_per_min", "dmg_per_min", "cs_per_min", "vision_per_min"]

def load_raw(raw_dir):
    """ Reads the four raw Kaggle tables this project uses, keyed by table name
    """
    missing = [name for name in RAW_FILES if not (raw_dir / name).exists()]
    if missing:
        raise SystemExit(f"Missing raw files in {raw_dir}: {', '.join(missing)}\n"
                         "See data/README.md for where to download them.")

    return {name.removesuffix(".csv"): pd.read_csv(raw_dir / name) for name in RAW_FILES}

def filter_matches(match):
    """ Keeps Summoner's Rift games (queue type CLASSIC) longer than 300 seconds
    from the KR and NA servers
    """
    keep = ((match["GameDuration"] > 300)
            & (match["QueueType"] == "CLASSIC")
            & (match["MatchId"].str.startswith(("KR_", "NA1_"))))

    return match[keep].dropna()

def build_games(summoner_match, matches, champions, match_stats):
    """ Joins players, matches, champions, and per-game stats into one table with
    one row per player per game
    """
    games = summoner_match.merge(matches, left_on="MatchFk", right_on="MatchId",
                                 how="inner", validate="many_to_one")
    games = games.drop(columns=["MatchFk", "Patch"])

    champion_names = champions.set_index("ChampionId")["ChampionName"]
    games["ChampionName"] = games["ChampionFk"].map(champion_names)

    # Remove every row where a player shows up more than once in the same match
    duplicates = games.duplicated(["SummonerFk", "MatchId"], keep=False)
    games = games[~duplicates]

    # Keep players with at least 10 games
    game_counts = games["SummonerFk"].value_counts()
    active = game_counts[game_counts >= 10].index
    games = games[games["SummonerFk"].isin(active)]

    return games.merge(match_stats, left_on="SummonerMatchId", right_on="SummonerMatchFk",
                       how="inner", validate="one_to_one")

def add_per_minute_stats(games):
    """ Adds KDA and gold, damage, CS, and vision score per minute
    """
    games = games.copy()
    minutes = games["GameDuration"] / 60

    games["kda"] = (games["kills"] + games["assists"]) / games["deaths"].clip(lower=1)  # avoid ÷0
    games["gold_per_min"] = games["TotalGold"] / minutes
    games["dmg_per_min"] = games["DmgDealt"] / minutes
    games["cs_per_min"] = games["MinionsKilled"] / minutes
    games["vision_per_min"] = games["visionScore"] / minutes

    return games

def add_performance(games):
    """ Scores each game: z-score every metric within its champion (so each game is
    compared with other games on the same champion), then average the z-scores
    """
    games = games.copy()
    z = games.groupby("ChampionFk")[METRICS].transform(lambda s: (s - s.mean()) / s.std())
    games["performance"] = z.mean(axis=1)

    return games

def summarize(games):
    """ Collapses to one row per player-champion pair. Returns player_champ (games, wins)
    and pc_perf (games, wins, average performance)
    """
    keys = ["SummonerFk", "ChampionFk", "ChampionName"]

    player_champ = games.groupby(keys).agg(games=("Win", "size"),
                                           wins=("Win", "sum")).reset_index()
    pc_perf = games.groupby(keys).agg(games=("Win", "size"),
                                      wins=("Win", "sum"),
                                      performance=("performance", "mean")).reset_index()

    return player_champ, pc_perf

# ----------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the processed CSV files from the raw Kaggle tables.")
    parser.add_argument("--raw-dir", type=Path, default=DATA_DIR / "raw",
                        help="folder with the raw Kaggle CSV files (default: data/raw)")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR,
                        help="folder to write player_champ.csv and pc_perf.csv to (default: data)")
    args = parser.parse_args()

    raw = load_raw(args.raw_dir)
    matches = filter_matches(raw["MatchTbl"])
    games = build_games(raw["SummonerMatchTbl"], matches, raw["ChampionTbl"], raw["MatchStatsTbl"])
    games = add_performance(add_per_minute_stats(games))
    player_champ, pc_perf = summarize(games)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    player_champ.to_csv(args.out_dir / "player_champ.csv", index=False)
    pc_perf.to_csv(args.out_dir / "pc_perf.csv", index=False)

    print(f"{player_champ['SummonerFk'].nunique()} players, "
          f"{player_champ['ChampionName'].nunique()} champions, "
          f"{player_champ['games'].sum()} player-games")
    print(f"wrote {args.out_dir / 'player_champ.csv'} and {args.out_dir / 'pc_perf.csv'}")
