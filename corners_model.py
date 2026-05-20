"""
CornersModel: Predicts expected corners using Poisson regression.

Training data columns expected:
    home_team     : str  - name of the home side
    away_team     : str  - name of the away side
    home_corners  : int  - corners won by the home side  (HC on football-data.co.uk)
    away_corners  : int  - corners won by the away side  (AC on football-data.co.uk)
    date          : date-like - used for recency ordering (same format as model.py)

Each team is characterised by four ratings (all relative to the league average):
    home_corner_attack  - corners the team wins when playing at home
    home_corner_defense - corners the team concedes when playing at home
    away_corner_attack  - corners the team wins when playing away
    away_corner_defense - corners the team concedes when playing away

Prediction formulas
-------------------
    expected_home = home_corner_attack(home_team) * away_corner_defense(away_team)
                    * league_avg_home_corners

    expected_away = away_corner_attack(away_team) * home_corner_defense(home_team)
                    * league_avg_away_corners

Note: multiplying attack * opponent_defense already divides and re-multiplies by the
league average (the standard Dixon-Coles decomposition), so the formula collapses to
the one above.
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson


class CornersModel:
    """
    Poisson model for predicting corner counts in a football match.

    Recency weighting mirrors the approach used in PoissonModel (model.py):
    the ``recency_limit`` most-recent matches for each team receive
    ``recent_weight``; all older matches receive ``older_weight``.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        use_recency_weight: bool = True,
        recency_limit: int = 5,
        recent_weight: float = 1.0,
        older_weight: float = 0.3,
    ):
        """
        Initialise the CornersModel.

        :param use_recency_weight: If True, recent matches carry more weight.
        :param recency_limit: Number of most-recent matches that receive the
                              full ``recent_weight``.
        :param recent_weight: Weight applied to the ``recency_limit`` most
                              recent matches per team.
        :param older_weight: Weight applied to all matches beyond
                             ``recency_limit``.
        """
        self.use_recency_weight: bool = use_recency_weight
        self.recency_limit: int = recency_limit
        self.recent_weight: float = recent_weight
        self.older_weight: float = older_weight

        self.avg_home_corners: float = 0.0
        self.avg_away_corners: float = 0.0
        self.teams_stats: dict = {}
        self.trained: bool = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, df: pd.DataFrame) -> bool:
        """
        Fit the model from historical corner data.

        :param df: DataFrame with at minimum these columns:
                   home_team, away_team, home_corners, away_corners, date
        :returns: True on success, False if data is insufficient.
        """
        required_cols = {"home_team", "away_team", "home_corners", "away_corners", "date"}
        missing = required_cols - set(df.columns)
        if missing:
            print(
                "[-] CornersModel.train() error: missing columns: "
                + ", ".join(sorted(missing))
            )
            return False

        if df.empty:
            print("[-] CornersModel.train() error: training DataFrame is empty.")
            return False

        # Drop rows with NaN in the key columns so calculations are clean
        df = df.dropna(subset=["home_corners", "away_corners"]).copy()

        if len(df) == 0:
            print(
                "[-] CornersModel.train() error: no valid rows after "
                "dropping NaN corner values."
            )
            return False

        num_matches = len(df)
        self.avg_home_corners = df["home_corners"].sum() / num_matches
        self.avg_away_corners = df["away_corners"].sum() / num_matches

        if self.avg_home_corners == 0 or self.avg_away_corners == 0:
            print(
                "[-] CornersModel.train() error: league-average corners are "
                "zero - cannot normalise ratings."
            )
            return False

        all_teams = pd.concat([df["home_team"], df["away_team"]]).unique()
        self.teams_stats = {}

        for team in all_teams:
            team_matches = df[
                (df["home_team"] == team) | (df["away_team"] == team)
            ].copy()

            # Sort descending so index 0 == most recent match
            team_matches = team_matches.sort_values(by="date", ascending=False)

            if len(team_matches) == 0:
                continue

            # Assign recency weights
            weights = []
            for idx in range(len(team_matches)):
                if self.use_recency_weight and idx < self.recency_limit:
                    weights.append(self.recent_weight)
                else:
                    weights.append(self.older_weight)

            team_matches["match_weight"] = weights

            home_matches = team_matches[team_matches["home_team"] == team]
            away_matches = team_matches[team_matches["away_team"] == team]

            if len(home_matches) == 0 or len(away_matches) == 0:
                # Cannot build both home and away ratings; skip team
                continue

            # --- Weighted averages ----------------------------------------
            w_home = home_matches["match_weight"]
            w_away = away_matches["match_weight"]

            # Home: corners the team wins at home
            weighted_home_attack = (
                np.sum(home_matches["home_corners"] * w_home) / np.sum(w_home)
            )
            # Home: corners the team concedes at home
            weighted_home_defense = (
                np.sum(home_matches["away_corners"] * w_home) / np.sum(w_home)
            )
            # Away: corners the team wins when playing away
            weighted_away_attack = (
                np.sum(away_matches["away_corners"] * w_away) / np.sum(w_away)
            )
            # Away: corners the team concedes when playing away
            weighted_away_defense = (
                np.sum(away_matches["home_corners"] * w_away) / np.sum(w_away)
            )

            # --- Normalise to league-average ratings ----------------------
            home_corner_attack = weighted_home_attack / self.avg_home_corners
            home_corner_defense = weighted_home_defense / self.avg_away_corners
            away_corner_attack = weighted_away_attack / self.avg_away_corners
            away_corner_defense = weighted_away_defense / self.avg_home_corners

            self.teams_stats[team] = {
                "home_corner_attack": home_corner_attack,
                "home_corner_defense": home_corner_defense,
                "away_corner_attack": away_corner_attack,
                "away_corner_defense": away_corner_defense,
                "games_played": len(home_matches) + len(away_matches),
            }

        if len(self.teams_stats) == 0:
            print(
                "[-] CornersModel.train() error: no team had sufficient "
                "home AND away data to build ratings."
            )
            return False

        self.trained = True
        print(
            "[+] CornersModel trained for "
            + str(len(self.teams_stats))
            + " teams."
            + "  League avg home corners: "
            + f"{self.avg_home_corners:.2f}"
            + "  |  away corners: "
            + f"{self.avg_away_corners:.2f}"
        )
        return True

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_corners(self, home_team: str, away_team: str) -> dict | None:
        """
        Predict corner counts for a match between ``home_team`` and
        ``away_team``.

        :param home_team: Name of the home side (must exist in training data).
        :param away_team: Name of the away side (must exist in training data).
        :returns: Dictionary of predictions, or None if either team is
                  unknown or the model has not been trained.

        Returned keys
        -------------
        expected_home         float  - Poisson lambda for home corners
        expected_away         float  - Poisson lambda for away corners
        expected_total        float  - sum of the two lambdas
        over_8_5 / under_8_5  float  - P(total corners > 8.5 / <= 8.5)
        over_9_5 / under_9_5  float
        over_10_5 / under_10_5 float
        score_prob_matrix     ndarray (5x5) home_corners x away_corners joint
                              probabilities for 0..4 corners each side
        """
        if not self.trained:
            print("[-] CornersModel: predict called before model was trained.")
            return None

        if home_team not in self.teams_stats:
            print(
                "[-] CornersModel: no training data for home team '"
                + home_team
                + "'."
            )
            return None

        if away_team not in self.teams_stats:
            print(
                "[-] CornersModel: no training data for away team '"
                + away_team
                + "'."
            )
            return None

        try:
            hs = self.teams_stats[home_team]
            as_ = self.teams_stats[away_team]

            # Expected corners for each side
            # Formula: team_attack * opponent_defense * league_avg
            # (attack and defense are already normalised against league avg,
            #  so multiplying by league_avg recovers the raw expected value)
            expected_home = (
                hs["home_corner_attack"]
                * as_["away_corner_defense"]
                * self.avg_home_corners
            )
            expected_away = (
                as_["away_corner_attack"]
                * hs["home_corner_defense"]
                * self.avg_away_corners
            )
            expected_total = expected_home + expected_away

            # --- Over / Under using Poisson CDF ---------------------------
            # P(total > threshold) requires convolution of two Poisson RVs.
            # For integer thresholds X.5, we use the compound distribution
            # by marginalising over all (h, a) pairs where h + a > threshold.
            # For reasonable corner ranges (0-30) this is fast enough.

            def _over_prob(threshold: float) -> float:
                """P(home_corners + away_corners > threshold)."""
                max_each = 30
                p_over = 0.0
                for h in range(max_each + 1):
                    ph = poisson.pmf(h, expected_home)
                    for a in range(max_each + 1):
                        if h + a > threshold:
                            p_over += ph * poisson.pmf(a, expected_away)
                return min(p_over, 1.0)

            over_8_5 = _over_prob(8.5)
            over_9_5 = _over_prob(9.5)
            over_10_5 = _over_prob(10.5)

            # --- 5x5 joint probability matrix (0..4 corners each side) ---
            matrix_size = 5
            score_prob_matrix = np.zeros((matrix_size, matrix_size))
            for h in range(matrix_size):
                for a in range(matrix_size):
                    score_prob_matrix[h, a] = (
                        poisson.pmf(h, expected_home)
                        * poisson.pmf(a, expected_away)
                    )

            return {
                "expected_home": expected_home,
                "expected_away": expected_away,
                "expected_total": expected_total,
                "over_8_5": over_8_5,
                "under_8_5": 1.0 - over_8_5,
                "over_9_5": over_9_5,
                "under_9_5": 1.0 - over_9_5,
                "over_10_5": over_10_5,
                "under_10_5": 1.0 - over_10_5,
                "score_prob_matrix": score_prob_matrix,
            }

        except Exception as exc:
            print(
                "[-] CornersModel.predict_corners() error for '"
                + home_team
                + "' vs '"
                + away_team
                + "': "
                + str(exc)
            )
            return None

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def is_trained(self) -> bool:
        """Return True if the model has been successfully trained."""
        return self.trained

    def get_team_corner_ratings(self) -> pd.DataFrame:
        """
        Return a DataFrame with every team's corner ratings.

        Columns: team, home_corner_attack, home_corner_defense,
                 away_corner_attack, away_corner_defense, games_played
        """
        rows = []
        for team, stats in self.teams_stats.items():
            rows.append(
                {
                    "team": team,
                    "home_corner_attack": stats["home_corner_attack"],
                    "home_corner_defense": stats["home_corner_defense"],
                    "away_corner_attack": stats["away_corner_attack"],
                    "away_corner_defense": stats["away_corner_defense"],
                    "games_played": stats["games_played"],
                }
            )
        return pd.DataFrame(rows)
