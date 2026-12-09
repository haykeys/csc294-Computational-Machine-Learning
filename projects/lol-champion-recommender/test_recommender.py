import pytest
import pandas as pd
import numpy as np
import recommender

@pytest.fixture
def small_matrix():
    """ A small 3x2 matrix
    """
    return np.array([[1, 1],
                     [2, 2],
                     [3, 3]])

@pytest.fixture
def sample_data():
    """ Provides a reusable sample data for user tests.
    Has 4 users.
    """
    return pd.DataFrame({
        "SummonerFk": [1, 1, 2, 2, 2, 3, 3, 4, 4, 4],
        "ChampionName": ["Ahri", "Soraka", 
                         "Ahri", "Blitzcrank", "Soraka", 
                         "Caitlyn", "Aphelios", 
                         "Irelia", "Ahri", "Caitlyn"],
        "games": [5, 5, 
                  4, 8, 15,
                  3, 21,
                  7, 8, 3],
        "performance": [-0.5, -0.5,
                        0.15, 0.1, 0.8,
                        -0.5, -0.8,
                        1.15, 0, 1.25]
    })

@pytest.fixture
def sample_run(sample_data):
    """ Runs the full algorithm on the sample data
    """

    games = recommender.pivot_matrix(sample_data, "games", fill_value=0)
    perf = recommender.pivot_matrix(sample_data, "performance")

    # Preference based - change k value to 2 since less data
    X, row_avg = recommender.normalize_pc(games)
    U, S, Vt = recommender.decompose(X)
    reconstructed_games = recommender.reconstruct(U, S, Vt, row_avg, 2)

    # Performance based - change k value to 3
    U2, S2, Vt2 = recommender.decompose(perf)
    reconstructed_perf = recommender.reconstruct(U2, S2, Vt2, 0, 3)

    return games, perf, reconstructed_games, reconstructed_perf

# ---------------------TESTS---------------------

# -------------- test pivot_matrix -------------

def test_pivot_matrix_games_type_shape(sample_data):
    games = recommender.pivot_matrix(sample_data, "games", fill_value=0)
    assert isinstance(games, pd.DataFrame)
    assert games.shape == (4, 6)


def test_pivot_matrix_games_nan(sample_data):
    games = recommender.pivot_matrix(sample_data, "games", fill_value=0)
    assert not games.isna().any().any()

# -------------- test normalize_pc -------------

def test_normalize_pc_games_type_shape(sample_data):
    games = recommender.pivot_matrix(sample_data, "games", fill_value=0)
    X, row_avg = recommender.normalize_pc(games)
    assert isinstance(X, np.ndarray)
    assert X.shape == games.shape
    assert row_avg.shape == (4, 1)

def test_normalize_pc_games_reverse_computation(sample_data):
    games = recommender.pivot_matrix(sample_data, "games", fill_value=0)
    X, rowavg = recommender.normalize_pc(games)
    assert np.allclose(X + rowavg, np.log1p(games))

def test_normalize_pc_rows_have_zero_mean(sample_data):
    games = recommender.pivot_matrix(sample_data, "games", fill_value=0)
    X, _ = recommender.normalize_pc(games)
    assert np.allclose(X.mean(axis=1), 0)

# -------------- test decompose -------------

def test_decompose_games_type_shapes(small_matrix):
    U, S, Vt = recommender.decompose(small_matrix)
    assert isinstance(U, np.ndarray)
    assert U.shape == (3, 2)
    assert S.shape == (2,)
    assert Vt.shape == (2, 2)

def test_decompose_singular_values_sorted_nonnegative(small_matrix):
    _, S, _ = recommender.decompose(small_matrix)
    assert np.all(S >= 0)
    assert np.all(np.diff(S) <= 0)

def test_decompose_treats_nan_as_zero():
    with_nan = np.array([[1.0, np.nan],
                         [np.nan, 2.0],
                         [3.0, 1.0]])
    _, S, _ = recommender.decompose(with_nan)
    _, S_zeros, _ = np.linalg.svd(np.nan_to_num(with_nan), full_matrices=False)
    assert not np.isnan(S).any()
    assert np.allclose(S, S_zeros)

# -------------- test reconstruct -------------

def test_reconstruct_games_type_shape(sample_run):
    games, perf, reconstructed_games, reconstructed_perf = sample_run
    assert isinstance(reconstructed_games, np.ndarray)
    assert reconstructed_games.shape == games.shape

def test_reconstruct_full_rank_recovers_original(sample_data):
    """ Keeping every dimension should give back the original (log-scaled) play counts
    """
    games = recommender.pivot_matrix(sample_data, "games", fill_value=0)
    X, row_avg = recommender.normalize_pc(games)
    U, S, Vt = recommender.decompose(X)
    assert np.allclose(recommender.reconstruct(U, S, Vt, row_avg, len(S)), np.log1p(games))

def test_reconstruct_error_shrinks_as_k_grows(sample_data):
    """ Keeping more dimensions should never make the reconstruction worse
    """
    games = recommender.pivot_matrix(sample_data, "games", fill_value=0)
    X, _ = recommender.normalize_pc(games)
    U, S, Vt = recommender.decompose(X)
    errors = [np.linalg.norm(X - recommender.reconstruct(U, S, Vt, 0, k))
              for k in range(1, len(S) + 1)]
    assert all(bigger_k <= smaller_k + 1e-12 for smaller_k, bigger_k in zip(errors, errors[1:]))

# -------------- test recommend -------------

def test_recommend_games_return_type_size(sample_run):
    games, perf, reconstructed_games, reconstructed_perf = sample_run
    result = recommender.recommend(games, perf, reconstructed_games, reconstructed_perf, 1, 3)
    assert isinstance(result, tuple)
    assert len(result) == 4

def test_recommend_returns_champion_names(sample_run):
    games = sample_run[0]
    top_preference, top_performance, _, _ = recommender.recommend(*sample_run, player_id=2)
    for champ in top_preference + top_performance:
        assert isinstance(champ, str)
        assert champ in games.columns

@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_recommend_returns_n_items(sample_run, n):
    # player 1 has played 2 of the 6 champions, so 4 are left to recommend
    top_preference, top_performance, _, _ = recommender.recommend(*sample_run, player_id=1, n=n)
    assert len(top_preference) == n
    assert len(top_performance) == n

def test_recommend_first_pick_has_highest_score(sample_run):
    games, _, reconstructed_games, reconstructed_perf = sample_run
    top_preference, top_performance, _, _ = recommender.recommend(*sample_run, player_id=1, n=1)

    row = games.index.get_loc(1)
    unplayed = (games.iloc[row] == 0).to_numpy()
    for top, reconstructed in [(top_preference[0], reconstructed_games),
                               (top_performance[0], reconstructed_perf)]:
        top_score = reconstructed[row][games.columns.get_loc(top)]
        assert np.isclose(top_score, reconstructed[row][unplayed].max())

def test_recommend_unknown_player_raises(sample_run):
    with pytest.raises(KeyError):
        recommender.recommend(*sample_run, player_id=999)

def test_recommend_mismatched_shapes_raises(sample_run):
    games, perf, reconstructed_games, reconstructed_perf = sample_run
    with pytest.raises(ValueError):
        recommender.recommend(games, perf.iloc[:, :-1], reconstructed_games, reconstructed_perf,
                              player_id=1)


# -------------- test to filter out items user has already rated (played) -------------

@pytest.mark.parametrize("player_id", [1, 2, 3, 4])
def test_recommend_excludes_played(sample_data, sample_run, player_id):
    played = set(sample_data.loc[sample_data["SummonerFk"] == player_id, "ChampionName"])

    top_preference, top_performance, played_games, played_perf = recommender.recommend(*sample_run, player_id=player_id)

    assert played.isdisjoint(top_preference)
    assert played.isdisjoint(top_performance)
    assert set(played_games.index) == played
    assert set(played_perf.index) == played
