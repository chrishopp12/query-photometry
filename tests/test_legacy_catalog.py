"""Legacy catalog provider: an outage is an error, an empty sky is no_match."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from astropy.coordinates import SkyCoord

from sedphot.catalogs import legacy
from sedphot.results import STATUS_ERROR, STATUS_NO_MATCH

if TYPE_CHECKING:
    import pytest

COORD = SkyCoord(150.0, 2.0, unit='deg')


def test_outage_is_an_error_not_a_missing_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """With every Data Lab route down, the provider reports an error at once."""
    calls = []

    def routes_down(query: str, label: str) -> tuple[pd.DataFrame, str]:
        calls.append(query)
        raise ConnectionError("HTTP 504")

    monkeypatch.setattr(legacy, 'run_query', routes_down)
    result = legacy.query(COORD, 2.0)
    assert result.status == STATUS_ERROR
    assert 'outage' in result.message
    assert len(calls) == 1   # no radius expansion while the service is down


def test_empty_sky_is_no_match_after_expanding(monkeypatch: pytest.MonkeyPatch) -> None:
    """A service that answers with no rows yields no_match after the full expansion."""
    calls = []

    def nothing_there(query: str, label: str) -> tuple[pd.DataFrame, str]:
        calls.append(query)
        return pd.DataFrame(), 'https://datalab.test/query'

    monkeypatch.setattr(legacy, 'run_query', nothing_there)
    result = legacy.query(COORD, 2.0)
    assert result.status == STATUS_NO_MATCH
    assert result.meta['endpoint'] == 'https://datalab.test/query'
    assert len(calls) == 5
