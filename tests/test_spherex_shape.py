"""SPHEREx shape resolution: a failed Tractor lookup aborts the extraction."""
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord

import sedphot.catalogs.legacy as legacy
import sedphot.spherex as spherex_mod
from sedphot import pipeline
from sedphot.results import STATUS_ERROR

COORD = SkyCoord(217.0, 56.9, unit='deg')


# ------------------------------------
# query_shape lookup outcomes
# ------------------------------------
def test_query_shape_raises_when_every_route_fails(monkeypatch):
    def routes_down(query, label):
        raise ConnectionError("HTTP 504")

    monkeypatch.setattr(legacy, 'run_query', routes_down)
    with pytest.raises(RuntimeError, match="every Data Lab route"):
        legacy.query_shape(COORD)


def test_query_shape_empty_is_none(monkeypatch):
    monkeypatch.setattr(legacy, 'run_query',
                        lambda query, label: (pd.DataFrame(), 'https://datalab.test/query'))
    assert legacy.query_shape(COORD) is None


# ------------------------------------
# run_spherex abort behavior
# ------------------------------------
def _forbid_fetch(monkeypatch):
    submitted = []
    monkeypatch.setattr(spherex_mod, 'fetch',
                        lambda *a, **k: submitted.append(1))
    return submitted


def test_lookup_failure_aborts_before_submitting(monkeypatch, tmp_path):
    monkeypatch.setattr(legacy, 'query_shape',
                        lambda coord, **kw: (_ for _ in ()).throw(
                            RuntimeError("shape query failed on every Data Lab route")))
    submitted = _forbid_fetch(monkeypatch)
    result = pipeline.run_spherex(COORD, 'x', tmp_path, model='sersic')
    assert result.status == STATUS_ERROR
    assert 'aborting' in result.message
    assert not submitted


def test_no_usable_shape_aborts_before_submitting(monkeypatch, tmp_path):
    monkeypatch.setattr(legacy, 'query_shape', lambda coord, **kw: None)
    submitted = _forbid_fetch(monkeypatch)
    result = pipeline.run_spherex(COORD, 'x', tmp_path, model='sersic')
    assert result.status == STATUS_ERROR
    assert '--model psf' in result.message
    assert not submitted
