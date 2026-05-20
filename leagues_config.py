"""
leagues_config.py
-----------------
Centralized configuration registry for all supported leagues.
Defines data sources, Betano URLs, and column mappings used by the
multi-league data loading system.

Supported formats:
    'extra' - football-data.co.uk extra leagues (e.g. BRA.csv)
              Columns: Country, League, Season, Date, Home, Away, HG, AG, Res
    'main'  - football-data.co.uk main leagues (e.g. E0.csv)
              Columns: Div, Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, HC, AC, HY, AY
"""

LEAGUES = {
    'brasileirao_a': {
        'name': 'Brasileirao Serie A',
        'name_pt': 'Brasileirao Serie A',
        'betano_league_url': 'https://br.betano.com/sport/futebol/brasil/brasileirao-serie-a/10016/',
        'fdco_url': 'https://www.football-data.co.uk/new/BRA.csv',
        'fdco_format': 'extra',   # 'extra' or 'main'
        'has_corners': False,
        'has_cards': False,
        'country': 'Brazil',
        'col_home': 'Home',
        'col_away': 'Away',
        'col_home_goals': 'HG',
        'col_away_goals': 'AG',
        'col_home_corners': None,
        'col_away_corners': None,
        'col_home_yellow': None,
        'col_away_yellow': None,
    },
    'premier_league': {
        'name': 'Premier League',
        'name_pt': 'Premier League (Inglaterra)',
        'betano_league_url': 'https://br.betano.com/sport/futebol/inglaterra/premier-league/10007/',
        'fdco_url': 'https://www.football-data.co.uk/mmz4281/2526/E0.csv',
        'fdco_format': 'main',
        'has_corners': True,
        'has_cards': True,
        'country': 'England',
        'col_home': 'HomeTeam',
        'col_away': 'AwayTeam',
        'col_home_goals': 'FTHG',
        'col_away_goals': 'FTAG',
        'col_home_corners': 'HC',
        'col_away_corners': 'AC',
        'col_home_yellow': 'HY',
        'col_away_yellow': 'AY',
    },
    'la_liga': {
        'name': 'La Liga',
        'name_pt': 'La Liga (Espanha)',
        'betano_league_url': 'https://br.betano.com/sport/futebol/espanha/la-liga/10014/',
        'fdco_url': 'https://www.football-data.co.uk/mmz4281/2526/SP1.csv',
        'fdco_format': 'main',
        'has_corners': True,
        'has_cards': True,
        'country': 'Spain',
        'col_home': 'HomeTeam',
        'col_away': 'AwayTeam',
        'col_home_goals': 'FTHG',
        'col_away_goals': 'FTAG',
        'col_home_corners': 'HC',
        'col_away_corners': 'AC',
        'col_home_yellow': 'HY',
        'col_away_yellow': 'AY',
    },
    'serie_a_italy': {
        'name': 'Serie A (Italy)',
        'name_pt': 'Serie A (Italia)',
        'betano_league_url': 'https://br.betano.com/sport/futebol/italia/serie-a/10024/',
        'fdco_url': 'https://www.football-data.co.uk/mmz4281/2526/I1.csv',
        'fdco_format': 'main',
        'has_corners': True,
        'has_cards': True,
        'country': 'Italy',
        'col_home': 'HomeTeam',
        'col_away': 'AwayTeam',
        'col_home_goals': 'FTHG',
        'col_away_goals': 'FTAG',
        'col_home_corners': 'HC',
        'col_away_corners': 'AC',
        'col_home_yellow': 'HY',
        'col_away_yellow': 'AY',
    },
    'bundesliga': {
        'name': 'Bundesliga',
        'name_pt': 'Bundesliga (Alemanha)',
        'betano_league_url': 'https://br.betano.com/sport/futebol/alemanha/bundesliga/10015/',
        'fdco_url': 'https://www.football-data.co.uk/mmz4281/2526/D1.csv',
        'fdco_format': 'main',
        'has_corners': True,
        'has_cards': True,
        'country': 'Germany',
        'col_home': 'HomeTeam',
        'col_away': 'AwayTeam',
        'col_home_goals': 'FTHG',
        'col_away_goals': 'FTAG',
        'col_home_corners': 'HC',
        'col_away_corners': 'AC',
        'col_home_yellow': 'HY',
        'col_away_yellow': 'AY',
    },
}

# Ordered list of all registered league IDs
LEAGUE_IDS: list = list(LEAGUES.keys())


def get_league(league_id: str) -> dict:
    """
    Return the configuration dict for the given league ID.

    Parameters
    ----------
    league_id : str
        Key identifying the league (e.g. 'premier_league').

    Returns
    -------
    dict
        League configuration dictionary.

    Raises
    ------
    KeyError
        If the league_id is not found in the registry.
    """
    if league_id not in LEAGUES:
        raise KeyError(
            f"Liga '{league_id}' nao encontrada. "
            f"Opcoes validas: {LEAGUE_IDS}"
        )
    return LEAGUES[league_id]
