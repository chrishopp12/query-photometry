"""
datalab.py

NOIRLab Data Lab Query Transport
---------------------------------------------------------
Runs one SQL query against the NOIRLab Data Lab database, which hosts the
Legacy Surveys Tractor tables and the copy of Gaia DR3 that sedphot reads.
Two routes reach the same database: the query service that Data Lab's own
client uses, then the TAP endpoint. Each route gets one attempt per round,
limited to SERVICE_TIMEOUT_S. A route that errors or times out hands over
to the next at once; a route that answers is authoritative even when it
returns no rows (retry.try_services).

Requirements:
    astropy, pandas, requests

Notes:
    Queries are PostgreSQL with the q3c extension
    ('t' = q3c_radial_query(...)), which both routes accept.
    The query service answers in CSV; the TAP route asks for a VOTable,
    the format astroquery's TAP client reads. Either way the caller gets a
    DataFrame, and a query that matches nothing still carries its columns.
    Float32 columns from TAP pass through the same text the query service
    sends, so both routes give identical float64 values.
"""
from __future__ import annotations

import re
import warnings
from io import BytesIO, StringIO

import numpy as np
import pandas as pd
import requests
from astropy.table import Table

from .retry import try_services


# ------------------------------------
# Constants
# ------------------------------------
QUERY_SERVICE_URL = "https://datalab.noirlab.edu/query/query"
TAP_URL = "https://datalab.noirlab.edu/tap"
TAP_SYNC_URL = f"{TAP_URL}/sync"

# The token Data Lab's own client sends when nobody is logged in.
ANON_TOKEN = "anonymous.0.0.anon_access"

# One attempt on one route gives up after this long, so a route that hangs
# costs a bounded wait before the other route is tried.
SERVICE_TIMEOUT_S = 60.0


# ------------------------------------
# Routes
# ------------------------------------
def _query_service(query: str) -> pd.DataFrame:
    """Run one query through Data Lab's query service.

    Parameters
    ----------
    query : str
        SQL against the Data Lab database.

    Returns
    -------
    result_df : pd.DataFrame
        The rows returned; no rows when the query matched nothing.

    Raises
    ------
    RuntimeError
        When the service answers with an error.
    """
    # async=False asks for the rows in the response itself; the service
    # answers a request without it with an error message.
    response = requests.get(
        QUERY_SERVICE_URL,
        params={'sql': query, 'ofmt': 'csv', 'async': 'False'},
        headers={'X-DL-AuthToken': ANON_TOKEN},
        timeout=SERVICE_TIMEOUT_S,
    )
    text = response.text
    if response.status_code != 200 or text.lstrip().startswith('Error'):
        raise RuntimeError(f"HTTP {response.status_code}: {text.strip()[:200]}")
    result_df = pd.read_csv(StringIO(text))
    return result_df


def _tap(query: str) -> pd.DataFrame:
    """Run one query through Data Lab's synchronous TAP endpoint.

    Parameters
    ----------
    query : str
        SQL against the Data Lab database.

    Returns
    -------
    result_df : pd.DataFrame
        The rows returned; no rows when the query matched nothing.

    Raises
    ------
    requests.HTTPError
        When the endpoint answers with an HTTP error.
    RuntimeError
        When the answer holds no table, as a TAP error document does.
    """
    response = requests.post(
        TAP_SYNC_URL,
        data={'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'votable', 'QUERY': query},
        timeout=SERVICE_TIMEOUT_S,
    )
    response.raise_for_status()
    # Columns take each field's name (the SQL column name), not its XML ID,
    # which a service may set to a placeholder such as col_0.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result_table = Table.read(BytesIO(response.content), format='votable',
                                      use_names_over_ids=True)
    except Exception as err:
        # A TAP error document states the reason in its QUERY_STATUS element.
        status = re.search(r'<INFO[^>]*QUERY_STATUS[^>]*>(.*?)</INFO>', response.text, re.DOTALL)
        detail = status.group(1).strip() if status else response.text.strip()
        raise RuntimeError(f"no table in the TAP answer: {detail[:200]}") from err
    result_df = _float32_as_text(result_table.to_pandas())
    return result_df


def _float32_as_text(table_df: pd.DataFrame) -> pd.DataFrame:
    """The frame with every float32 column read again from its shortest decimal text.

    Parameters
    ----------
    table_df : pd.DataFrame
        A table as the VOTable reader returns it.

    Returns
    -------
    result_df : pd.DataFrame
        The same table with each float32 column as the float64 values the
        query service's CSV gives for it.

    Notes
    -----
    The query service sends each float32 value as its shortest decimal text,
    which pd.read_csv turns into the nearest float64. A VOTable keeps the
    float32 itself, and widening it gives a different float64 (0.1 becomes
    0.10000000149011612), which changes the sixth decimal of a bright
    galaxy's flux in microjanskys. Writing those columns as text and reading
    them back the same way gives both routes the same values.
    """
    float32 = [column for column in table_df.columns if table_df[column].dtype == np.float32]
    if not float32:
        return table_df
    result_df = table_df.copy()
    result_df[float32] = pd.read_csv(StringIO(table_df[float32].to_csv(index=False)))[float32].to_numpy()
    return result_df


# ------------------------------------
# Query
# ------------------------------------
def run_query(query: str, label: str) -> tuple[pd.DataFrame, str]:
    """Run one query on the first Data Lab route that answers.

    Parameters
    ----------
    query : str
        SQL against the Data Lab database.
    label : str
        Log prefix.

    Returns
    -------
    result_df : pd.DataFrame
        The rows returned; no rows when the query matched nothing.
    endpoint : str
        URL of the route that answered.

    Raises
    ------
    Exception
        The last route's error when every route fails on every round.
    """
    # try_services stops on a truthy result, and a DataFrame has no truth
    # value, so each route returns a (frame, url) pair: a route that
    # answers ends the rotation however many rows it found.
    routes = [
        ("Data Lab query service", lambda: (_query_service(query), QUERY_SERVICE_URL)),
        ("Data Lab TAP", lambda: (_tap(query), TAP_URL)),
    ]
    result_df, endpoint = try_services(routes, label)
    return result_df, endpoint
