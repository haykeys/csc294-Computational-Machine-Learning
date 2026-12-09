from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

def pivot_matrix(df, values, fill_value=None):
    """ Takes a dataframe and pivots into a player x champion matrix, with values as
    columns to aggregate
    """
    return df.pivot_table(index="SummonerFk", columns="ChampionName",
                          values=values,
                          fill_value=fill_value)

def normalize_pc(pc_matrix):
    """ Converts the player_champ matrix to logarithmic scale and normalizes the data.
    X is the resulting matrix with rescaled + normalized data, used for future steps like SVD
    """
    L = np.log1p(pc_matrix.to_numpy())
    row_avg = L.mean(axis=1, keepdims=True)
    X = L - row_avg

    return X, row_avg

def decompose(X):
    """ Run SVD on the pre-processed data; if there exist NaN values, then replace with zeroes
    """
    X = np.asarray(X, dtype=float)
    if np.isnan(X).any():
        X = np.nan_to_num(X, nan=0.0)

    return np.linalg.svd(X, full_matrices=False)

def reconstruct(U, S, Vt, row_avg, k):
    """ Returns a reconstructed matrix keeping k number of dimensions
    """
    return np.dot(U[:,:k] * S[:k], Vt[:k,:]) + row_avg

def recommend(games, perf, reconstructed_games, reconstructed_perf, player_id, n=3):
    """ Returns top 3 recommended champions for the user selected, filtering out champions that the 
    user has previously played

    Args:
        perf: table (matrix) containing performance scores
        games: table (matrix) containing number of games played per champion (preference)
        reconstructed: reconstructed matrix using k dimensions after SVD
        player_id (int): unique player id number
    """
    if games.shape != perf.shape:
        raise ValueError("wrong dimensions of matrices.")
    if reconstructed_games.shape != reconstructed_perf.shape:
        raise ValueError("wrong dimensions of reconstructed matrices.")

    row = games.index.get_loc(player_id)

    games_row = games.iloc[row]
    perf_row = perf.iloc[row]
    played_filter = games.iloc[row] > 0

    played_games = games_row[played_filter].sort_values(ascending=False)

    played_perf = pd.DataFrame({
        "performance": perf_row[played_filter],
        "games": games.iloc[row][played_filter],
    }).sort_values("performance", ascending=False)

    scores_preference = reconstructed_games[row].copy()
    scores_preference[played_filter.to_numpy()] = -np.inf

    scores_performance = reconstructed_perf[row].copy()
    scores_performance[played_filter.to_numpy()] = -np.inf

    top3_played = list(games.columns[np.argsort(scores_preference)[::-1][:n]])
    top3_performance = list(perf.columns[np.argsort(scores_performance)[::-1][:n]])

    return top3_played, top3_performance, played_games, played_perf

# ----------------------------------------------------

if __name__ == "__main__":
    player_champ = pd.read_csv(DATA_DIR / "player_champ.csv")
    pc_perf = pd.read_csv(DATA_DIR / "pc_perf.csv")

    games = pivot_matrix(player_champ, "games", fill_value=0)
    perf = pivot_matrix(pc_perf, "performance")
    perf = perf.reindex(index=games.index, columns=games.columns)

    # Preference based (k=8)
    X, row_avg = normalize_pc(games)
    U, S, Vt = decompose(X)
    reconstructed_games = reconstruct(U, S, Vt, row_avg, 8)

    # Performance based (k=11)
    U2, S2, Vt2 = decompose(perf)
    reconstructed_perf = reconstruct(U2, S2, Vt2, 0, 11)

    player_id = [6244, 2483]

    for id in player_id:
        top3_played, top3_performance, played_games, played_perf = recommend(games, perf, 
                                                      reconstructed_games, reconstructed_perf, 
                                                      player_id=id)
        print(f"\nplayer id: {id}")
        print("top 3 recommendations based on preference: ", top3_played)
        print("top 3 recommendations based on performance: ", top3_performance)
        print("top 3 played champions: \n", played_games.head(3))
        print("top 3 performance champions: \n", played_perf.head(3))