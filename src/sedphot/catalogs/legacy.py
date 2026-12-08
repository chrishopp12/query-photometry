"""
legacy.py

Legacy Surveys Tractor Catalog Provider
---------------------------------------------------------
Closest-source photometry from the Legacy Surveys Tractor catalog hosted by
NOIRLab Data Lab: optical broadbands plus the unWISE forced photometry
carried in the same table (the WISE measurement matched to the Legacy
source model -- distinct provenance from AllWISE). Every query goes through
sedphot.datalab, which tries Data Lab's query service and then its TAP
endpoint.

The data release is selectable: DR10 adds i-band and the southern DECam
sky; DR9 covers the BASS/MzLS north. The per-band Milky Way transmission
columns are queried and carried per row.

WISE rows are labeled WISE_Wn; the source column separates this
unWISE-forced photometry from AllWISE's (band identity is the filter,
provenance is the source column).

Beyond the closest-source provider interface, the same table feeds the
scene measurement engine: query_scene returns every Tractor source in a
cone above an r-band flux floor -- shape, per-band flux, PSF-size, and
fit-quality columns, brightest-first -- for modeling the field around a
target rather than measuring the target itself. The scene is that modeled
field; see measure/recipe.py for the recipe these columns feed.

Column conventions:
    Tractor flux_* are nanomaggies; flux_ivar_* are 1/nanomaggy^2.
    mw_transmission_* are the per-band MW transmission factors (<=1);
    fluxes are emitted AS-MEASURED (not dereddened) with the factor carried
    in the mw_transmission column.

Requirements:
    numpy, pandas, astropy

Notes:
    Negative Tractor fluxes are legitimate non-detections and are preserved.
    A position outside the release footprint exhausts the radius expansion
    and reports no_match with a hint to try the other release.
    When every Data Lab route fails, query() reports an error instead: an
    outage says nothing about whether the catalog holds the source.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord, match_coordinates_sky

from ..datalab import run_query
from ..results import STATUS_ERROR, STATUS_NO_MATCH, STATUS_OK, ProviderResult
from ..retry import with_expanding_radius
from ..schema import make_row
from ..units import (NANOMAGGY_TO_UJY, flux_err_to_mag_err, nanomaggy_to_ujy,
                     ujy_to_mag)


# ------------------------------------
# Constants
# ------------------------------------
# Datalab table and band set per data release. DR10 adds i-band (DECam south);
# DR9 is the release covering the BASS/MzLS north.
LEGACY_TABLES = {
    'dr10': 'ls_dr10.tractor',
    'dr9': 'ls_dr9.tractor',
}
LEGACY_BANDS = {
    'dr10': ('g', 'r', 'i', 'z', 'W1', 'W2', 'W3', 'W4'),
    'dr9': ('g', 'r', 'z', 'W1', 'W2', 'W3', 'W4'),
}

# One default release for every verb -- catalog rows, cutout pixels, and
# the scene catalog must come from the same reduction, so no stage may
# default differently from the others. DR10 remains a --legacy-dr flag
# away where its southern i-band coverage applies.
LEGACY_DR_DEFAULT = 'dr9'


def _columns(band: str) -> tuple[str, str, str]:
    """Tractor flux, inverse-variance, and MW-transmission columns for a band."""
    suffix = band.lower()
    return f'flux_{suffix}', f'flux_ivar_{suffix}', f'mw_transmission_{suffix}'


# ------------------------------------
# Query
# ------------------------------------
def _query_once(coord: SkyCoord, radius_arcsec: float, *, dr: str, holder: dict) -> list[dict]:
    """One cone query; closest source; one row per band. [] when nothing is
    within the radius; raises when every Data Lab route fails."""
    table = LEGACY_TABLES[dr]
    bands = LEGACY_BANDS[dr]
    ra = float(coord.ra.deg)
    dec = float(coord.dec.deg)
    radius_deg = radius_arcsec / 3600.0

    band_cols = []
    for band in bands:
        band_cols.extend(_columns(band))
    query = f"""
    SELECT ra, dec, brickname, release,
           {', '.join(band_cols)}
    FROM {table}
    WHERE brick_primary = 1
      AND 't' = q3c_radial_query(ra, dec, {ra:.8f}, {dec:.8f}, {radius_deg:.8f})
    """

    result, endpoint = run_query(query, f"Legacy {dr.upper()}")
    holder['endpoint'] = endpoint
    if result.empty:
        return []

    # Among all returned sources, pick the one closest to the target.
    src_coords = SkyCoord(result['ra'].values, result['dec'].values, unit=u.deg)
    idx, sep, _ = match_coordinates_sky(coord, src_coords)
    sep_arcsec = float(sep.arcsec[0])
    src = result.iloc[int(idx)]
    holder['brickname'] = str(src['brickname'])
    holder['release'] = int(src['release'])
    holder['radius_used'] = radius_arcsec

    rows = []
    for band in bands:
        flux_col, ivar_col, mwt_col = _columns(band)
        flux_nm = float(src.get(flux_col, np.nan))
        ivar_nm = float(src.get(ivar_col, np.nan))
        mw_transmission = float(src.get(mwt_col, np.nan))

        # Tractor stores negative fluxes for non-detections; keep them
        # (SED fitters handle flux PDFs that straddle zero).
        flux_ujy = nanomaggy_to_ujy(flux_nm) if np.isfinite(flux_nm) else np.nan

        if np.isfinite(ivar_nm) and ivar_nm > 0:
            flux_err_ujy = nanomaggy_to_ujy(1.0 / np.sqrt(ivar_nm))
        else:
            flux_err_ujy = np.nan

        mag = ujy_to_mag(flux_ujy)
        mag_err = flux_err_to_mag_err(flux_ujy, flux_err_ujy)

        # Filter identity in the label, provenance in the source string.
        if band.startswith('W'):
            band_label = f'WISE_{band}'
            source = f'unWISE_Legacy_{dr.upper()}'
        else:
            band_label = f'Legacy_{band}'
            source = f'Legacy_{dr.upper()}'

        rows.append(make_row(
            band=band_label,
            flux_ujy=flux_ujy,
            flux_err_ujy=flux_err_ujy,
            mag=mag,
            mag_err=mag_err,
            target_ra=float(coord.ra.deg),
            target_dec=float(coord.dec.deg),
            match_ra=float(src['ra']),
            match_dec=float(src['dec']),
            sep_arcsec=sep_arcsec,
            flags='',
            source=source,
            mw_transmission=mw_transmission,
        ))

    return rows


def query(coord: SkyCoord, radius_arcsec: float, *,
          dr: str = LEGACY_DR_DEFAULT) -> ProviderResult:
    """Query the Legacy Tractor catalog for the closest source.

    Parameters
    ----------
    coord : SkyCoord
        Target position.
    radius_arcsec : float
        Starting search radius; expands on no-match.
    dr : str
        Data release, 'dr10' or 'dr9'. [default: LEGACY_DR_DEFAULT]

    Returns
    -------
    result : ProviderResult
        One row per band on success; a no_match result when the catalog
        holds nothing within the expanded radius; an error result when every
        Data Lab route fails. meta carries the answering endpoint and
        brickname/release.
    """
    if dr not in LEGACY_TABLES:
        raise ValueError(f"unknown Legacy release {dr!r}; known: {sorted(LEGACY_TABLES)}")

    holder: dict = {}
    try:
        rows = with_expanding_radius(
            lambda c, r: _query_once(c, r, dr=dr, holder=holder),
            coord, radius_arcsec, f"Legacy {dr.upper()}",
        )
    except Exception as e:
        return ProviderResult(
            provider='legacy', status=STATUS_ERROR,
            message=f"every Data Lab route failed ({type(e).__name__}: {e}); "
                    f"an outage, not evidence that the source is absent",
            meta={'endpoint': None, 'table': LEGACY_TABLES[dr]},
        )
    if rows:
        return ProviderResult(
            provider='legacy', status=STATUS_OK, rows=rows,
            radius_used=holder.get('radius_used'),
            meta={'endpoint': holder.get('endpoint'), 'table': LEGACY_TABLES[dr],
                  'brickname': holder.get('brickname'), 'release': holder.get('release')},
        )
    other = 'dr9' if dr == 'dr10' else 'dr10'
    return ProviderResult(
        provider='legacy', status=STATUS_NO_MATCH,
        message=f"no {LEGACY_TABLES[dr]} source found; if outside the {dr.upper()} "
                f"footprint try --legacy-dr {other}",
        meta={'endpoint': holder.get('endpoint'), 'table': LEGACY_TABLES[dr]},
    )


# ------------------------------------
# Morphology (forced-model shapes)
# ------------------------------------
# Tractor profile types carrying a usable galaxy shape, with the Sersic index
# fixed by type where the fit did not free it.
_TYPE_N = {'SER': None, 'DEV': 4.0, 'EXP': 1.0, 'REX': 1.0}


def shape_from_tractor(type_: str, sersic_n: float, shape_r: float,
                       e1: float, e2: float) -> dict | None:
    """Tractor morphology columns -> sky-frame Sersic shape, or None.

    Parameters
    ----------
    type_ : str
        Tractor profile type (SER/DEV/EXP/REX yield a shape; PSF/DUP do not).
    sersic_n : float
        The `sersic` column; consumed only for type SER.
    shape_r : float
        Half-light radius, arcsec.
    e1, e2 : float
        Ellipticity components; |e| = (a-b)/(a+b), PA = atan2(e2, e1)/2
        east of north.

    Returns
    -------
    shape_sky : dict or None
        {'n', 'ellip' (1 - b/a), 'pa_deg', 'reff_arcsec'}, or None when the
        type or shape parameters cannot define an extended model.
    """
    typ = str(type_).strip().upper()
    if typ not in _TYPE_N:
        return None
    n = _TYPE_N[typ]
    if n is None:
        n = float(sersic_n)
        if not np.isfinite(n) or n <= 0:
            return None
    if not np.isfinite(shape_r) or shape_r <= 0:
        return None
    e = float(np.hypot(e1, e2))
    if e >= 1:
        return None
    ba = (1.0 - e) / (1.0 + e)
    pa_deg = float(np.degrees(0.5 * np.arctan2(e2, e1)) % 180.0)
    return {'n': n, 'ellip': 1.0 - ba, 'pa_deg': pa_deg,
            'reff_arcsec': float(shape_r)}


def query_shape(coord: SkyCoord, radius_arcsec: float = 2.0, *,
                dr: str = LEGACY_DR_DEFAULT) -> tuple[dict, dict] | None:
    """Closest-source Tractor shape for a forced source model.

    Forced here is sedphot's sense: the model's shape is frozen and only its
    amplitude is fit.

    One-shot cone query (no radius expansion: a shape grabbed from a wider
    search risks the wrong source).

    Returns
    -------
    (shape_sky, origin) : tuple or None
        shape_from_tractor() dict plus an origin dict whose 'source' string
        names the table, profile type, and match separation. None means the
        position genuinely has no usable extended shape (nothing within the
        radius, or an unresolved PSF/DUP source).

    Raises
    ------
    RuntimeError
        When every Data Lab route fails. Service failure is kept distinct
        from no-usable-shape so callers can refuse to substitute a
        degenerate image-fit shape for a transient outage.
    """
    table = LEGACY_TABLES[dr]
    ra = float(coord.ra.deg)
    dec = float(coord.dec.deg)
    query = f"""
    SELECT ra, dec, type, sersic, shape_r, shape_e1, shape_e2
    FROM {table}
    WHERE brick_primary = 1
      AND 't' = q3c_radial_query(ra, dec, {ra:.8f}, {dec:.8f},
                                 {radius_arcsec / 3600.0:.8f})
    """

    try:
        result, _ = run_query(query, "Legacy shape")
    except Exception as e:
        raise RuntimeError(f"{table} shape query failed on every Data Lab route: "
                           f"{type(e).__name__}: {e}") from e
    if result.empty:
        print(f"  [Legacy shape] no {table} source within {radius_arcsec:.1f}\"")
        return None

    src_coords = SkyCoord(result['ra'].values, result['dec'].values, unit=u.deg)
    idx, sep, _ = match_coordinates_sky(coord, src_coords)
    src = result.iloc[int(idx)]
    shape_sky = shape_from_tractor(src['type'], src['sersic'], src['shape_r'],
                                   src['shape_e1'], src['shape_e2'])
    typ = str(src['type']).strip().upper()
    if shape_sky is None:
        print(f"  [Legacy shape] {table} source is type {typ}; no extended shape")
        return None
    origin = {'source': f"{table} {typ}, sep {float(sep.arcsec[0]):.2f}\""}
    return shape_sky, origin


# ------------------------------------
# Scene catalog (full cone)
# ------------------------------------
def scene_cols(dr: str) -> tuple[str, ...]:
    """Columns the scene engine and the SPHEREx planner consume, for one release.

    Position and shape to render each source, then flux / PSF size /
    reduced chi-square per optical band (DR10 adds the i-band set), then
    the unWISE W1 flux the SPHEREx planner can rank neighbors by, then
    the r-band blend diagnostics. Building the list from the release
    keeps the query valid on both tables: DR9 has no i-band columns, and
    a SELECT naming a missing column fails outright.
    """
    optical = [band for band in LEGACY_BANDS[dr] if not band.startswith('W')]
    cols = ['ra', 'dec', 'type', 'sersic', 'shape_r', 'shape_e1', 'shape_e2']
    for prefix in ('flux', 'psfsize', 'rchisq'):
        cols.extend(f'{prefix}_{band}' for band in optical)
    return tuple(cols + ['flux_w1', 'fracflux_r', 'fracin_r'])


def query_scene(
        coord: SkyCoord,
        radius_arcsec: float,
        *,
        dr: str = LEGACY_DR_DEFAULT,
        min_flux_nmgy: float = 0.5,
        cache_path: str | Path | None = None,
) -> pd.DataFrame:
    """Every Tractor source in a cone for scene construction, cache-first.

    Unlike query(), which reduces to the closest source, this returns the
    whole field above a flux floor so the measurement engine can model
    the target's neighbors.

    Parameters
    ----------
    coord : SkyCoord
        Cone center.
    radius_arcsec : float
        Cone radius.
    dr : str
        Data release, 'dr10' or 'dr9'. [default: LEGACY_DR_DEFAULT]
    min_flux_nmgy : float
        Flux floor (nanomaggies) applied to the BRIGHTEST of the
        release's optical bands: fainter sources contribute too little
        light in any band to earn a scene component, while an r-only
        floor silently drops very red sources that are bright in z and
        invisible in r -- unmodeled, unmasked point sources in the red
        bands. [default: 0.5]
    cache_path : str or Path, optional
        CSV cache. When the file exists it is read and returned with no
        network call; otherwise the query result is written there.

    Returns
    -------
    scene_df : pd.DataFrame
        scene_cols(dr) plus a 'uJy' column (flux_r in microjanskys),
        sorted brightest-first in flux_r with a fresh 0..n-1 index. The
        frame is identical whether it came from the cache or the network.
    """
    if dr not in LEGACY_TABLES:
        raise ValueError(f"unknown Legacy release {dr!r}; known: {sorted(LEGACY_TABLES)}")

    cache = Path(cache_path) if cache_path is not None else None
    if cache is not None and cache.exists():
        scene_df = pd.read_csv(cache)
    else:
        table = LEGACY_TABLES[dr]
        ra = float(coord.ra.deg)
        dec = float(coord.dec.deg)
        radius_deg = radius_arcsec / 3600.0
        optical = [band for band in LEGACY_BANDS[dr]
                   if not band.startswith('W')]
        floor = ' OR '.join(f'flux_{band} > {min_flux_nmgy}'
                            for band in optical)
        query = f"""
        SELECT {', '.join(scene_cols(dr))}
        FROM {table}
        WHERE brick_primary = 1
          AND 't' = q3c_radial_query(ra, dec, {ra:.8f}, {dec:.8f}, {radius_deg:.8f})
          AND ({floor})
        """

        scene_df, _ = run_query(query, f"Legacy {dr.upper()} scene")
        if cache is not None:
            # Write, then read back: the network path returns exactly what
            # a later cache hit will return (the CSV round trip normalizes
            # dtypes).
            scene_df.to_csv(cache, index=False)
            scene_df = pd.read_csv(cache)

    # Applied after load on both paths, so cache and network agree: a
    # microjansky mirror of flux_r, then brightest-first ordering.
    scene_df['uJy'] = scene_df['flux_r'] * NANOMAGGY_TO_UJY
    return scene_df.sort_values('flux_r', ascending=False).reset_index(drop=True)
