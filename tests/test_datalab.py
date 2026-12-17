"""Data Lab transport: each route reads its answer, and run_query rotates routes."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from sedphot import datalab

if TYPE_CHECKING:
    from collections.abc import Callable

# A TAP answer whose fields carry placeholder IDs, as some services send.
VOTABLE_WITH_PLACEHOLDER_IDS = b"""<?xml version="1.0"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
 <RESOURCE type="results">
  <INFO name="QUERY_STATUS" value="OK"/>
  <TABLE>
   <FIELD ID="col_0" name="ra" datatype="double"/>
   <FIELD ID="col_1" name="brickname" datatype="char" arraysize="*"/>
   <DATA><TABLEDATA>
    <TR><TD>150.0</TD><TD>1500p020</TD></TR>
   </TABLEDATA></DATA>
  </TABLE>
 </RESOURCE>
</VOTABLE>"""

# A TAP answer with a float32 column, as Data Lab sends the Tractor fluxes.
VOTABLE_WITH_FLOAT32 = b"""<?xml version="1.0"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
 <RESOURCE type="results">
  <INFO name="QUERY_STATUS" value="OK"/>
  <TABLE>
   <FIELD name="flux_r" datatype="float"/>
   <FIELD name="ra" datatype="double"/>
   <DATA><TABLEDATA>
    <TR><TD>0.1</TD><TD>150.0</TD></TR>
    <TR><TD>12.345678</TD><TD>150.5</TD></TR>
   </TABLEDATA></DATA>
  </TABLE>
 </RESOURCE>
</VOTABLE>"""

TAP_ERROR_DOCUMENT = b"""<?xml version="1.0"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
 <RESOURCE type="results">
  <INFO name="QUERY_STATUS" value="ERROR">column x does not exist</INFO>
 </RESOURCE>
</VOTABLE>"""


class FakeResponse:
    """requests.Response stand-in carrying a status code and a body."""

    def __init__(self, status_code: int, content: bytes) -> None:
        self.status_code = status_code
        self.content = content
        self.text = content.decode()

    def raise_for_status(self) -> None:
        """Raise as requests does for an HTTP error status."""
        if self.status_code >= 400:
            raise datalab.requests.HTTPError(f"HTTP {self.status_code}")


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a regression from sleeping through the retry backoff."""
    monkeypatch.setattr(time, 'sleep', lambda s: None)


# ------------------------------------
# Query service route
# ------------------------------------
def test_query_service_asks_for_rows_in_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The request carries async=False, the anonymous token and the time limit."""
    calls = []

    def fake_get(url: str, **kwargs: object) -> FakeResponse:
        calls.append((url, kwargs))
        return FakeResponse(200, b"ra,dec\n150.0,2.0\n")

    monkeypatch.setattr(datalab.requests, 'get', fake_get)
    result_df = datalab._query_service("SELECT ra, dec FROM t")
    assert result_df.to_dict('list') == {'ra': [150.0], 'dec': [2.0]}
    url, kwargs = calls[0]
    assert url == datalab.QUERY_SERVICE_URL
    assert kwargs['params']['async'] == 'False'   # otherwise the service answers with an error
    assert kwargs['headers']['X-DL-AuthToken'] == datalab.ANON_TOKEN
    assert kwargs['timeout'] == datalab.SERVICE_TIMEOUT_S


def test_query_service_header_only_answer_keeps_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """A query that matches nothing still returns its columns."""
    monkeypatch.setattr(datalab.requests, 'get',
                        lambda url, **kwargs: FakeResponse(200, b"ra,dec,flux_r\n"))
    result_df = datalab._query_service("SELECT ra, dec, flux_r FROM t")
    assert result_df.empty
    assert list(result_df.columns) == ['ra', 'dec', 'flux_r']


@pytest.mark.parametrize('status, body', [
    (200, b"Error in query(). Try checking that you are logged in."),
    (400, b'Error: column "x" does not exist'),
])
def test_query_service_error_answer_raises(monkeypatch: pytest.MonkeyPatch, status: int,
                                           body: bytes) -> None:
    """An error message is an error whether it arrives with HTTP 200 or 400."""
    monkeypatch.setattr(datalab.requests, 'get',
                        lambda url, **kwargs: FakeResponse(status, body))
    with pytest.raises(RuntimeError, match='Error'):
        datalab._query_service("SELECT x FROM t")


# ------------------------------------
# TAP route
# ------------------------------------
def test_tap_names_columns_by_field_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Columns take the SQL column names, not placeholder XML IDs."""
    monkeypatch.setattr(datalab.requests, 'post',
                        lambda url, **kwargs: FakeResponse(200, VOTABLE_WITH_PLACEHOLDER_IDS))
    result_df = datalab._tap("SELECT ra, brickname FROM t")
    assert result_df.to_dict('list') == {'ra': [150.0], 'brickname': ['1500p020']}


def test_tap_float32_columns_match_the_query_service(monkeypatch: pytest.MonkeyPatch) -> None:
    """A float32 column comes back as the float64 values the query service's CSV gives."""
    monkeypatch.setattr(datalab.requests, 'post',
                        lambda url, **kwargs: FakeResponse(200, VOTABLE_WITH_FLOAT32))
    monkeypatch.setattr(datalab.requests, 'get',
                        lambda url, **kwargs: FakeResponse(200, b"flux_r,ra\n0.1,150.0\n12.345678,150.5\n"))
    tap_df = datalab._tap("SELECT flux_r, ra FROM t")
    service_df = datalab._query_service("SELECT flux_r, ra FROM t")
    assert tap_df['flux_r'].dtype == 'float64'
    assert tap_df.to_dict('list') == service_df.to_dict('list')


def test_tap_error_document_raises_with_its_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    """A TAP error document raises, quoting the reason the service gave."""
    monkeypatch.setattr(datalab.requests, 'post',
                        lambda url, **kwargs: FakeResponse(200, TAP_ERROR_DOCUMENT))
    with pytest.raises(RuntimeError, match='column x does not exist'):
        datalab._tap("SELECT x FROM t")


# ------------------------------------
# Route rotation
# ------------------------------------
def test_run_query_falls_back_to_tap(monkeypatch: pytest.MonkeyPatch) -> None:
    """A query service that errors hands the query to TAP."""
    frame = pd.DataFrame({'ra': [150.0]})

    def service_down(query: str) -> pd.DataFrame:
        raise ConnectionError("query service down")

    monkeypatch.setattr(datalab, '_query_service', service_down)
    monkeypatch.setattr(datalab, '_tap', lambda query: frame)
    result_df, endpoint = datalab.run_query("SELECT ra FROM t", "test")
    assert endpoint == datalab.TAP_URL
    assert result_df.equals(frame)


def test_run_query_takes_an_answer_with_no_rows_as_final(monkeypatch: pytest.MonkeyPatch) -> None:
    """A route that answers with no rows ends the rotation; TAP is not asked."""
    tap_calls = []
    monkeypatch.setattr(datalab, '_query_service', lambda query: pd.DataFrame({'ra': []}))
    monkeypatch.setattr(datalab, '_tap', lambda query: tap_calls.append(query))
    result_df, endpoint = datalab.run_query("SELECT ra FROM t", "test")
    assert endpoint == datalab.QUERY_SERVICE_URL
    assert result_df.empty
    assert tap_calls == []


def test_run_query_raises_when_every_route_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """With every route down, both rounds run and the last error is raised."""
    calls = []

    def down(name: str) -> Callable[[str], pd.DataFrame]:
        def route(query: str) -> pd.DataFrame:
            calls.append(name)
            raise ConnectionError(f"{name} down")
        return route

    monkeypatch.setattr(datalab, '_query_service', down('service'))
    monkeypatch.setattr(datalab, '_tap', down('tap'))
    with pytest.raises(ConnectionError, match='tap down'):
        datalab.run_query("SELECT ra FROM t", "test")
    assert calls == ['service', 'tap', 'service', 'tap']
