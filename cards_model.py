"""
CardsModel: Predicts expected yellow cards using Poisson regression.

Training data columns expected:
    home_team  : str      - name of the home side
    away_team  : str      - name of the away side
    home_cards : int      - yellow cards shown to the home side (HY on football-data.co.uk)
    away_cards : int      - yellow cards shown to the away side (AY on football-data.co.uk)
    date       : date-like - used for recency ordering (same format as model.py)

WARNING - Higher variance than corners
--------------------------------------
Yellow-card counts exhibit considerably higher match-to-match variance than
corner counts.  A single red card, referee style, or late-game desperation
can inflate totals unpredictably.  Over/under probabilities produced by this
model should be treated as indicative and combined with contextual factors
such as referee history, rivalry strength, and league disciplinary trends.
Confidence intervals around the Poisson lambda will be wide; use accordingly.

Each team is characterised by four normalised ratings:
    home_card_attack   - cards the team earns at home (own discipline)
    home_card_defense  - cards the opponent earns when visiting this team
    away_card_attack   - cards the team earns when playing away
    away_card_defense  - cards the opponent earns when hosting this team

Prediction formulas
-------------------
    expected_home_cards = home_card_attack(home_team)
                          * away_card_defense(away_team)
                          * league_avg_home_cards

    expected_away_cards = away_card_attack(away_team)
                          * home_card_defense(home_team)
                          * league_avg_away_cards
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson


class CardsModel:
    """
    Poisson model for predicting yellow-card counts in a football match.

    Recency weighting mirrors the approach used in PoissonModel (model.py)
    and CornersModel (corners_model.py): the ``recency_limit`` most-recent
    matches for each team receive ``recent_weight``; older matches receive
    ``older_weight``.

    .. note::
        This model only handles yellow cards (HY / AY columns on
        football-data.co.uk).  Red cards and total disciplinary points are
        not modelled here.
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
        Initialise the CardsModel.

        :param use_recency_weight: If True, recent matches carry more weight.
        :param recency_limit: Number of most-recent matches per team that
                              receive ``recent_weight``.
        :param recent_weight: Weight for the ``recency_limit`` most-recent
                              matches.
        :param older_weight: Weight for all matches beyond ``recency_limit``.
        """
        self.use_recency_weight: bool = use_recency_weight
        self.recency_limit: int = recency_limit
        self.recent_weight: float = recent_weight
        self.older_weight: float = older_weight

        self.avg_home_cards: float = 0.0
        self.avg_away_cards: float = 0.0
        self.teams_stats: dict = {}
        self.trained: bool = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, df: pd.DataFrame) -> bool:
        """
        Fit the model from historical yellow-card data.

        :param df: DataFrame with at minimum these columns:
                   home_team, away_team, home_cards, away_cards, date
        :returns: True on success, False if data is insufficient.
        """
        required_cols = {"home_team", "away_team", "home_cards", "away_cards", "date"}
        missing = required_cols - set(df.columns)
        if missing:
            print(
                "[-] CardsModel.train() error: missing columns: "
                + ", ".join(sorted(missing))
            )
            return False

        if df.empty:
            print("[-] CardsModel.train() error: training DataFrame is empty.")
            return False

        # Drop rows with NaN in the key columns so calculations are clean
        df = df.dropna(subset=["home_cards", "away_cards"]).copy()

        if len(df) == 0:
            print(
                "[-] CardsModel.train() error: no valid rows after "
                "dropping NaN card values."
            )
            return False

        num_matches = len(df)
        self.avg_home_cards = df["home_cards"].sum() / num_matches
        self.avg_away_cards = df["away_cards"].sum() / num_matches

        if self.avg_home_cards == 0 or self.avg_away_cards == 0:
            print(
                "[-] CardsModel.train() error: league-average card count is "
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

            # Own discipline at home
            weighted_home_attack = (
                np.sum(home_matches["home_cards"] * w_home) / np.sum(w_home)
            )
            # Cards provoked from opponents at home
            weighted_home_defense = (
                np.sum(home_matches["away_cards"] * w_home) / np.sum(w_home)
            )
            # Own discipline away
            weighted_away_attack = (
                np.sum(away_matches["away_cards"] * w_away) / np.sum(w_away)
            )
            # Cards provoked from opponents when away
            weighted_away_defense = (
                np.sum(away_matches["home_cards"] * w_away) / np.sum(w_away)
            )

            # --- Normalise to league-average ratings ----------------------
            home_card_attack = weighted_home_attack / self.avg_home_cards
            home_card_defense = weighted_home_defense / self.avg_away_cards
            away_card_attack = weighted_away_attack / self.avg_away_cards
            away_card_defense = weighted_away_defense / self.avg_home_cards

            self.teams_stats[team] = {
                "home_card_attack": home_card_attack,
                "home_card_defense": home_card_defense,
                "away_card_attack": away_card_attack,
                "away_card_defense": away_card_defense,
                "games_played": len(home_matches) + len(away_matches),
            }

        if len(self.teams_stats) == 0:
            print(
                "[-] CardsModel.train() error: no team had sufficient "
                "home AND away data to build ratings."
            )
            return False

        self.trained = True
        print(
            "[+] CardsModel trained for "
            + str(len(self.teams_stats))
            + " teams."
            + "  League avg home cards: "
            + f"{self.avg_home_cards:.2f}"
            + "  |  away cards: "
            + f"{self.avg_away_cards:.2f}"
        )
        return True

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_cards(self, home_team: str, away_team: str) -> dict | None:
        """
        Predict yellow-card counts for a match between ``home_team`` and
        ``away_team``.

        :param home_team: Name of the home side (must exist in training data).
        :param away_team: Name of the away side (must exist in training data).
        :returns: Dictionary of predictions, or None if either team is
                  unknown or the model has not been trained.

        Returned keys
        -------------
        expected_home          float - Poisson lambda for home cards
        expected_away          float - Poisson lambda for away cards
        expected_total         float - sum of the two lambdas
        over_3_5 / under_3_5  float - P(total cards > 3.5 / <= 3.5)
        over_4_5 / under_4_5  float
        score_prob_matrix      ndarray (5x5) home_cards x away_cards joint
                               probabilities for 0..4 cards each side

        .. warning::
            Yellow-card Poisson lambdas tend to be lower (2-4 per match)
            than corners (8-12), so the distribution has heavier tails
            relative to the mean.  Treat probabilities near 50 % with
            particular caution.
        """
        if not self.trained:
            print("[-] CardsModel: predict called before model was trained.")
            return None

        if home_team not in self.teams_stats:
            print(
                "[-] CardsModel: no training data for home team '"
                + home_team
                + "'."
            )
            return None

        if away_team not in self.teams_stats:
            print(
                "[-] CardsModel: no training data for away team '"
                + away_team
                + "'."
            )
            return None

        try:
            hs = self.teams_stats[home_team]
            as_ = self.teams_stats[away_team]

            # Expected cards for each side
            expected_home = (
                hs["home_card_attack"]
                * as_["away_card_defense"]
                * self.avg_home_cards
            )
            expected_away = (
                as_["away_card_attack"]
                * hs["home_card_defense"]
                * self.avg_away_cards
            )
            expected_total = expected_home + expected_away

            # --- Over / Under using compound Poisson distribution ---------
            # P(home_cards + away_cards > threshold) via enumeration.
            # Card counts rarely exceed ~10 per side, so max_each=20 is safe.

            def _over_prob(threshold: float) -> float:
                """P(home_cards + away_cards > threshold)."""
                max_each = 20
                p_over = 0.0
                for h in range(max_each + 1):
                    ph = poisson.pmf(h, expected_home)
                    for a in range(max_each + 1):
                        if h + a > threshold:
                            p_over += ph * poisson.pmf(a, expected_away)
                return min(p_over, 1.0)

            over_3_5 = _over_prob(3.5)
            over_4_5 = _over_prob(4.5)

            # --- 5x5 joint probability matrix (0..4 cards each side) -----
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
                "over_3_5": over_3_5,
                "under_3_5": 1.0 - over_3_5,
                "over_4_5": over_4_5,
                "under_4_5": 1.0 - over_4_5,
                "score_prob_matrix": score_prob_matrix,
            }

        except Exception as exc:
            print(
                "[-] CardsModel.predict_cards() error for '"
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

    def get_team_card_ratings(self) -> pd.DataFrame:
        """
        Return a DataFrame with every team's card ratings.

        Columns: team, home_card_attack, home_card_defense,
                 away_card_attack, away_card_defense, games_played
        """
        rows = []
        for team, stats in self.teams_stats.items():
            rows.append(
                {
                    "team": team,
                    "home_card_attack": stats["home_card_attack"],
                    "home_card_defense": stats["home_card_defense"],
                    "away_card_attack": stats["away_card_attack"],
                    "away_card_defense": stats["away_card_defense"],
                    "games_played": stats["games_played"],
                }
            )
        return pd.DataFrame(rows)
