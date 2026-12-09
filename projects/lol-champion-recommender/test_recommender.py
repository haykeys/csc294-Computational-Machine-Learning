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

# -------------- test decompose -------------

def test_decompose_games_type_shapes(small_matrix):
    U, S, Vt = recommender.decompose(small_matrix)
    assert isinstance(U, np.ndarray)
    assert U.shape == (3, 2)
    assert S.shape == (2,)
    assert Vt.shape == (2, 2)

# -------------- test reconstruct -------------

def test_reconstruct_games_type_shape(sample_run):
    games, perf, reconstructed_games, reconstructed_perf = sample_run
    assert isinstance(reconstructed_games, np.ndarray)
    assert reconstructed_games.shape == games.shape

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


# -------------- test to filter out items user has already rated (played) -------------

@pytest.mark.parametrize("player_id", [1, 2, 3, 4])
def test_recommend_excludes_played(sample_data, sample_run, player_id):
    played = set(sample_data.loc[sample_data["SummonerFk"] == player_id, "ChampionName"])

    top_preference, top_performance, played_games, played_perf = recommender.recommend(*sample_run, player_id=player_id)

    assert played.isdisjoint(top_preference)
    assert played.isdisjoint(top_performance)
    assert set(played_games.index) == played
    assert set(played_perf.index) == played
