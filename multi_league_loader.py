"""
multi_league_loader.py
----------------------
Downloads, caches, and standardizes match data from football-data.co.uk
for any league defined in leagues_config.py.

Supported source formats
------------------------
'extra'
    football-data.co.uk extra-league CSVs (e.g. BRA.csv).
    Key columns: Country, League, Season, Date, Home, Away, HG, AG, Res

'main'
    football-data.co.uk main-league CSVs (e.g. E0.csv, SP1.csv).
    Key columns: Div, Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR,
                 HC, AC, HY, AY

Standardized output columns
----------------------------
Required : home_team, away_team, home_score, away_score, date
Optional : home_corners, away_corners, home_yellow, away_yellow

Usage
-----
    from multi_league_loader import load_league_data

    df = load_league_data('premier_league', min_season_year=2023)
    df = load_league_data('brasileirao_a')
"""

from __future__ import annotations

import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from leagues_config import get_league

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CACHE_DIR = Path("leagues_cache")
CACHE_MAX_AGE_SECONDS = 12 * 3600          # 12 hours
REQUEST_TIMEOUT_SECONDS = 30
MAIN_DATE_FORMATS = ["%d/%m/%Y", "%d/%m/%y"]
EXTRA_DATE_FORMAT = "%d/%m/%Y"             # BRA.csv uses this format


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_cache_dir() -> None:
    """Create the cache directory if it does not exist."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(league_id: str) -> Path:
    """Return the expected cache file path for a given league."""
    return CACHE_DIR / f"{league_id}.csv"


def _is_cache_fresh(path: Path) -> bool:
    """
    Return True when the cached file exists and is younger than
    CACHE_MAX_AGE_SECONDS.
    """
    if not path.exists():
        return False
    age = time.time() - path.stat().st_mtime
    return age < CACHE_MAX_AGE_SECONDS


def _download_csv(url: str, dest: Path) -> None:
    """
    Download a CSV from *url* and write raw bytes to *dest*.

    Raises
    ------
    requests.HTTPError
        If the server returns a non-2xx status code.
    requests.RequestException
        On network / timeout errors.
    """
    print(f"[+] Baixando dados: {url}")
    response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    dest.write_bytes(response.content)
    print(f"[+] Salvo em cache: {dest}")


def _read_csv_with_fallback(path: Path) -> pd.DataFrame:
    """
    Read a CSV file, trying UTF-8 first and falling back to latin-1
    if a UnicodeDecodeError is raised.

    Parameters
    ----------
    path : Path
        Absolute or relative path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw DataFrame as returned by pandas.
    """
    for encoding in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=encoding, low_memory=False)
            return df
        except UnicodeDecodeError:
            continue
    # Should not be reached, but provides a safe fallback message
    raise ValueError(
        f"Nao foi possivel decodificar o arquivo '{path}' "
        "com UTF-8 nem latin-1."
    )


def _parse_dates_main(series: pd.Series) -> pd.Series:
    """
    Parse date strings from main-format CSVs, trying multiple formats.

    Parameters
    ----------
    series : pd.Series
        Raw string date column.

    Returns
    -------
    pd.Series
        Parsed datetime Series (NaT for unparseable values).
    """
    for fmt in MAIN_DATE_FORMATS:
        try:
            parsed = pd.to_datetime(series, format=fmt, errors="raise")
            return parsed
        except (ValueError, TypeError):
            continue
    # Last resort: let pandas infer
    return pd.to_datetime(series, errors="coerce", dayfirst=True)


def _parse_dates_extra(series: pd.Series) -> pd.Series:
    """
    Parse date strings from extra-format CSVs (BRA.csv style).

    Parameters
    ----------
    series : pd.Series
        Raw string date column.

    Returns
    -------
    pd.Series
        Parsed datetime Series.
    """
    parsed = pd.to_datetime(series, format=EXTRA_DATE_FORMAT, errors="coerce")
    # Fallback: let pandas infer if the fixed format leaves many NaTs
    null_ratio = parsed.isna().mean()
    if null_ratio > 0.3:
        parsed = pd.to_datetime(series, errors="coerce", dayfirst=True)
    return parsed


def _rename_optional_col(
    df: pd.DataFrame,
    src: Optional[str],
    dest: str,
) -> pd.DataFrame:
    """
    Rename *src* to *dest* in *df* when *src* is not None and exists
    as a column. Does nothing otherwise.
    """
    if src and src in df.columns:
        df = df.rename(columns={src: dest})
    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def normalize_team_name_for_league(name: str, league_id: str) -> str:  # noqa: ARG001
    """
    Normalize a team name for cross-referencing with Betano listings.

    The function applies the following transformations:
    1. Strip leading/trailing whitespace.
    2. Decompose Unicode characters and remove diacritics (accent marks),
       so that e.g. 'Atletico Madrid' matches 'Atletico Madrid'.
    3. Collapse internal whitespace to a single space.
    4. Title-case the result.

    The *league_id* parameter is accepted for future per-league overrides
    (e.g. special club name aliases) but is not used in the base
    implementation.

    Parameters
    ----------
    name : str
        Raw team name string.
    league_id : str
        League identifier (reserved for future per-league logic).

    Returns
    -------
    str
        Normalized team name suitable for fuzzy matching against Betano.
    """
    if not isinstance(name, str):
        return str(name)

    # Remove diacritics via Unicode decomposition
    nfd = unicodedata.normalize("NFD", name)
    ascii_safe = nfd.encode("ascii", errors="ignore").decode("ascii")

    # Collapse whitespace and title-case
    normalized = re.sub(r"\s+", " ", ascii_safe).strip().title()
    return normalized


def load_league_data(
    league_id: str,
    min_season_year: Optional[int] = None,
) -> pd.DataFrame:
    """
    Download (or load from cache) and standardize match data for a league.

    The function:
    1. Reads league configuration from ``leagues_config.get_league()``.
    2. Downloads the CSV from football-data.co.uk if the local cache is
       absent or older than 12 hours; otherwise uses the cached copy.
    3. Parses the CSV with encoding-safe reading (UTF-8 then latin-1).
    4. Renames source columns to standardized names:
       - ``home_team``, ``away_team``
       - ``home_score``, ``away_score``
       - ``home_corners``, ``away_corners``  (when available)
       - ``home_yellow``, ``away_yellow``    (when available)
       - ``date``
    5. Normalizes team names with ``.str.strip().str.title()``.
    6. Drops rows with NaN in ``home_score`` or ``away_score``.
    7. Filters rows to those whose ``date`` year >= *min_season_year*
       (when provided).
    8. Resets the index and returns a clean DataFrame.

    Parameters
    ----------
    league_id : str
        Key identifying the league (must exist in ``leagues_config.LEAGUES``).
    min_season_year : int, optional
        If provided, only rows whose date year is >= this value are returned.
        Useful for limiting data to recent seasons (e.g. ``min_season_year=2022``).

    Returns
    -------
    pd.DataFrame
        Standardized match DataFrame with columns as described above.

    Raises
    ------
    KeyError
        If *league_id* is not found in the league registry.
    requests.HTTPError
        If the remote CSV cannot be fetched.
    ValueError
        If the CSV cannot be decoded with any supported encoding.

    Examples
    --------
    >>> df = load_league_data('premier_league', min_season_year=2023)
    >>> df.columns.tolist()
    ['home_team', 'away_team', 'home_score', 'away_score',
     'home_corners', 'away_corners', 'home_yellow', 'away_yellow', 'date']

    >>> df_bra = load_league_data('brasileirao_a')
    >>> df_bra.columns.tolist()
    ['home_team', 'away_team', 'home_score', 'away_score', 'date']
    """
    config = get_league(league_id)
    fmt = config["fdco_format"]
    url = config["fdco_url"]

    _ensure_cache_dir()
    cache_file = _cache_path(league_id)

    # ------------------------------------------------------------------
    # Step 1: Fetch or use cached CSV
    # ------------------------------------------------------------------
    if _is_cache_fresh(cache_file):
        age_hours = (time.time() - cache_file.stat().st_mtime) / 3600
        print(
            f"[+] Usando cache para '{league_id}' "
            f"(idade: {age_hours:.1f}h) -> {cache_file}"
        )
    else:
        _download_csv(url, cache_file)

    # ------------------------------------------------------------------
    # Step 2: Read CSV with encoding fallback
    # ------------------------------------------------------------------
    print(f"[+] Lendo CSV: {cache_file}")
    raw_df = _read_csv_with_fallback(cache_file)

    # Drop fully empty rows/columns that some CSV exports contain
    raw_df.dropna(how="all", inplace=True)
    raw_df.dropna(axis=1, how="all", inplace=True)

    # ------------------------------------------------------------------
    # Step 3: Column renaming
    # ------------------------------------------------------------------
    rename_map: dict[str, str] = {
        config["col_home"]: "home_team",
        config["col_away"]: "away_team",
        config["col_home_goals"]: "home_score",
        config["col_away_goals"]: "away_score",
    }
    # Only rename columns that actually exist in the DataFrame
    rename_map = {k: v for k, v in rename_map.items() if k in raw_df.columns}
    df = raw_df.rename(columns=rename_map)

    # Optional columns (corners / cards)
    df = _rename_optional_col(df, config.get("col_home_corners"), "home_corners")
    df = _rename_optional_col(df, config.get("col_away_corners"), "away_corners")
    df = _rename_optional_col(df, config.get("col_home_yellow"), "home_yellow")
    df = _rename_optional_col(df, config.get("col_away_yellow"), "away_yellow")

    # ------------------------------------------------------------------
    # Step 4: Date parsing
    # ------------------------------------------------------------------
    if "Date" in df.columns:
        if fmt == "main":
            df["date"] = _parse_dates_main(df["Date"])
        else:
            df["date"] = _parse_dates_extra(df["Date"])
        df.drop(columns=["Date"], inplace=True)
    else:
        print(f"[+] Aviso: coluna 'Date' nao encontrada para '{league_id}'.")
        df["date"] = pd.NaT

    # ------------------------------------------------------------------
    # Step 5: For 'extra' format, filter to Brazilian Serie A rows only
    # ------------------------------------------------------------------
    if fmt == "extra" and "League" in df.columns:
        before = len(df)
        df = df[df["League"].str.strip() == "Serie A"].copy()
        after = len(df)
        print(
            f"[+] Filtro Serie A aplicado: {before} -> {after} linhas "
            f"({before - after} removidas)"
        )

    # ------------------------------------------------------------------
    # Step 6: Normalize team names
    # ------------------------------------------------------------------
    for col in ("home_team", "away_team"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    # ------------------------------------------------------------------
    # Step 7: Numeric coercion for score columns
    # ------------------------------------------------------------------
    for col in ("home_score", "away_score"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ------------------------------------------------------------------
    # Step 8: Drop rows missing essential score data
    # ------------------------------------------------------------------
    essential = [c for c in ("home_score", "away_score") if c in df.columns]
    before_drop = len(df)
    df.dropna(subset=essential, inplace=True)
    dropped = before_drop - len(df)
    if dropped:
        print(f"[+] {dropped} linhas removidas por score ausente.")

    # ------------------------------------------------------------------
    # Step 9: Filter by min_season_year
    # ------------------------------------------------------------------
    if min_season_year is not None and "date" in df.columns:
        before_filter = len(df)
        df = df[df["date"].dt.year >= min_season_year].copy()
        print(
            f"[+] Filtro de temporada >= {min_season_year}: "
            f"{before_filter} -> {len(df)} linhas."
        )

    # ------------------------------------------------------------------
    # Step 10: Select and order standard output columns
    # ------------------------------------------------------------------
    standard_cols = [
        "home_team",
        "away_team",
        "home_score",
        "away_score",
    ]
    optional_cols = [
        "home_corners",
        "away_corners",
        "home_yellow",
        "away_yellow",
    ]
    present_optional = [c for c in optional_cols if c in df.columns]
    output_cols = standard_cols + present_optional + ["date"]

    # Keep only columns that actually exist
    output_cols = [c for c in output_cols if c in df.columns]
    df = df[output_cols].copy()

    df.reset_index(drop=True, inplace=True)

    print(
        f"[+] '{config['name']}' carregado: "
        f"{len(df)} partidas, {len(df.columns)} colunas."
    )
    return df


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "brasileirao_a"
    print(f"[+] Teste rapido: carregando '{target}' ...")
    result = load_league_data(target)
    print(result.head(10).to_string(index=False))
    print(f"[+] Shape: {result.shape}")
    print(f"[+] Dtypes:\n{result.dtypes}")
