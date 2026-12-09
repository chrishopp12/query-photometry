"""
pipeline.py

Retrieval and Measurement Drivers
---------------------------------------------------------
Orchestration: resolve the target once, run the requested providers,
assemble the schema table, and write products + provenance. The one exception
is _resolve_shape, which fits the sky-frame Sersic shape an explicit
--sersic-from request needs; all other science lives in the providers and the
measurement engine.

Data products (under <out_dir>/Photometry/):
    <label>_catalog.csv               combined catalog photometry
    <label>_measured.csv              image measurements (scene-fit aperture
                                      or forced-model flux)
    <label>_sed.png                   combined SED figure
    <label>_overlay.png               catalog positions on the HAP composite
    <label>_*.provenance.json         provenance sidecars
    coverage_catalogs.json            per-provider status, catalog run
    coverage_measure.json             per-provider status, measurement run
    <Instrument>/                     cached images + QA/ per-band figures
    QA/growth_curves.png              all measured bands, one overlay
    scene/                            cached scene inputs (Tractor, Gaia)
    SPHEREx/table_photometry.<tag>.csv  raw spectrophotometry, one table
                                      per extraction config (run_spherex)

Requirements:
    numpy, pandas, astropy
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits

from .catalogs import CATALOG_PROVIDERS
from .catalogs.legacy import LEGACY_DR_DEFAULT
from .dered import apply_dereddening
from .images import IMAGE_PROVIDERS
from .images.legacy import ROUTE_AUTO
from .measure import recipe
from .measure.aperture import measurement_to_row
from .measure.engine import measure_band, order_bands, prepare_scene
from .measure.seats import save_registry
from .measure.stamp import ApertureCoverageError
from .provenance import write_sidecar
from .qa import plot_growth_curves, qa_scene_figure
from .results import (
    STATUS_ERROR,
    STATUS_NO_COVERAGE,
    STATUS_OK,
    ImageProduct,
    ProviderResult,
    absent_bands,
    print_coverage_summary,
    write_coverage_report,
)
from .schema import rows_to_frame

# Cache directory per image provider, under <out_dir>/Photometry/.
INSTRUMENT_DIRS = {'legacy': 'Legacy', 'panstarrs': 'PanSTARRS',
                   'sdss': 'SDSS', 'cfht': 'CFHT', 'hst': 'HST'}


def select_providers(registry, requested, skip=None) -> list[str]:
    """Resolve a provider selection against a registry.

    Parameters
    ----------
    registry : mapping
        The provider registry to select from.
    requested : list[str] or None
        Explicit provider names, or the literal ['all'] / ['none'].
        None means every provider, so an unstated selection keeps the
        stage running rather than silently dropping it.
    skip : iterable[str], optional
        Names to remove after selection, applied to either form.

    Returns
    -------
    selected : list[str]
        Registry order, so a run's provider sequence never depends on
        the order they were typed.
    """
    skip = set(skip or [])
    if requested is None or [r.lower() for r in requested] == ['all']:
        chosen = set(registry)
    elif [r.lower() for r in requested] == ['none']:
        chosen = set()
    else:
        unknown = [r for r in requested if r not in registry]
        if unknown:
            raise ValueError(f"unknown provider(s) {unknown}; "
                             f"known: {sorted(registry)} (or all/none)")
        chosen = set(requested)
    return [name for name in registry if name in chosen and name not in skip]


# ------------------------------------
# Catalog driver
# ------------------------------------
def run_catalogs(
        coord: SkyCoord,
        label: str,
        out_dir: str | Path,
        *,
        instruments: list[str],
        radius_arcsec: float = 2.0,
        legacy_dr: str = LEGACY_DR_DEFAULT,
        dered: bool = False,
        target_name: str | None = None,
) -> pd.DataFrame:
    """Query the requested catalog providers and write the combined table.

    Parameters
    ----------
    coord : SkyCoord
        Resolved target position.
    label : str
        Output stem (sanitized name or J-name).
    out_dir : str or Path
        Galaxy directory; products land in <out_dir>/Photometry/.
    instruments : list[str]
        Provider names from catalogs.CATALOG_PROVIDERS.
    radius_arcsec : float
        Starting search radius per provider. [default: 2.0]
    legacy_dr : str
        Legacy data release ('dr10' or 'dr9'). [default: LEGACY_DR_DEFAULT]
    dered : bool
        Apply MW dereddening (see dered.py tiers). [default: False]
    target_name : str, optional
        Original name string, recorded in the sidecar.

    Returns
    -------
    catalog_df : pd.DataFrame
        The combined photometry table (also written to CSV when non-empty).
    """
    unknown = [inst for inst in instruments if inst not in CATALOG_PROVIDERS]
    if unknown:
        raise ValueError(f"unknown catalog provider(s) {unknown}; "
                         f"known: {sorted(CATALOG_PROVIDERS)}")

    phot_dir = Path(out_dir) / "Photometry"
    phot_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nTarget: RA={coord.ra.deg:.6f}, Dec={coord.dec.deg:+.6f}  "
          f"(search radius={radius_arcsec:.1f}\")\n")

    results: list[ProviderResult] = []
    for name in instruments:
        print(f"=== {name} ===")
        provider = CATALOG_PROVIDERS[name]
        try:
            if name == 'legacy':
                result = provider(coord, radius_arcsec, dr=legacy_dr)
            else:
                result = provider(coord, radius_arcsec)
        except Exception as e:
            # Providers handle their own expected failures; this catches the
            # unexpected so one broken service never kills the run.
            result = ProviderResult(provider=name, status=STATUS_ERROR,
                                    message=f"{type(e).__name__}: {e}")
        results.append(result)
        print()

    catalog_df = rows_to_frame([row for r in results for row in r.rows])

    print("Provider summary:")
    print_coverage_summary(results)
    write_coverage_report(results, phot_dir / "coverage_catalogs.json")

    if catalog_df.empty:
        print("\nNo photometry retrieved from any catalog.")
        return catalog_df

    dered_meta = None
    if dered:
        print("\nApplying MW dereddening:")
        catalog_df, dered_meta = apply_dereddening(catalog_df, coord)

    out_csv = phot_dir / f"{label}_catalog.csv"
    catalog_df.to_csv(out_csv, index=False)
    write_sidecar(out_csv, {
        "kind": "catalog_photometry",
        "target": {"name": target_name, "label": label,
                   "ra_deg": float(coord.ra.deg), "dec_deg": float(coord.dec.deg)},
        "radius_arcsec": radius_arcsec,
        "instruments": instruments,
        "legacy_dr": legacy_dr if 'legacy' in instruments else None,
        "dereddening": dered_meta,
        "providers": {r.provider: {"status": r.status, "message": r.message, **r.meta}
                      for r in results},
    })
    print(f"\nSaved {len(catalog_df)} photometric points to: {out_csv}")
    print(catalog_df.to_string(index=False))

    return catalog_df


# ------------------------------------
# Measurement driver
# ------------------------------------
def _resolve_shape(
        products,
        coord,
        *,
        sersic_from,
        sersic_params,
        cutout_half_arcsec,
        sersic_seeing=None,
):
    """Resolve an explicit sky-frame Sersic shape.

    Explicit --sersic-params wins; otherwise the shape is fit on the
    requested band ('z' or 'Legacy_z'), defaulting to the reddest
    available optical band. The fit runs on a background-subtracted
    stamp with no neighbor handling -- explicit parameters, or the scene
    fit's own target refit, are the trusted paths.
    """
    from .measure.background import bin_plane
    from .measure.sersic import SERSIC_N_MAX, fit_sersic_shape, pa_east_of_north
    from .measure.stamp import load_stamp

    if sersic_params is not None:
        n, axis_ratio, pa_deg, reff_arcsec = [float(v) for v in sersic_params]
        if axis_ratio < 1.0:
            raise ValueError("--sersic-params axis_ratio is a/b >= 1")
        n_lo, n_hi = recipe.SERSIC_N_RANGE
        if not n_lo <= n <= n_hi:
            raise ValueError(f"--sersic-params n={n:g} is outside the fitted "
                             f"range [{n_lo:g}, {n_hi:g}]")
        if reff_arcsec <= 0.0:
            raise ValueError("--sersic-params reff_arcsec must be positive")
        shape_sky = dict(n=n, reff_arcsec=reff_arcsec,
                         ellip=1.0 - 1.0 / axis_ratio, pa_deg=pa_deg % 180.0)
        return shape_sky, {'source': 'explicit parameters'}

    if not products:
        raise ValueError("shape fit needs at least one fetched image "
                         "(or --sersic-params)")

    if sersic_from is not None:
        wanted = sersic_from.lower()
        matches = [p for p in products
                   if p.band.lower() == wanted
                   or f"{p.instrument}_{p.band}".lower() == wanted]
        if not matches:
            available = [f"{p.instrument}_{p.band}" for p in products]
            raise ValueError(f"--sersic-from {sersic_from!r} matches none of "
                             f"the fetched images: {available}")
        shape_product = matches[0]
    else:
        preference = ['z', 'y', 'i', 'r', 'g', 'u']
        ranked = sorted(products,
                        key=lambda p: preference.index(p.band.lower())
                        if p.band.lower() in preference else 99)
        shape_product = ranked[0]

    seeing = sersic_seeing if sersic_seeing is not None else shape_product.seeing_arcsec
    if sersic_seeing is None:
        print(f"  WARNING shape fit assumes PSF FWHM = {seeing:.2f}\" (a typical "
              f"value, not measured) -- n and r_eff are PSF-sensitive; supply "
              f"--sersic-seeing, or --sersic-params from a trusted fit")
    stamp = load_stamp(shape_product.path, shape_product.calib, coord,
                       cutout_half_arcsec=cutout_half_arcsec)
    raw = np.where(np.isfinite(stamp.data), stamp.data, 0.0)
    background = bin_plane(raw, stamp.good, stamp.rr, stamp.pixscale)
    sub = np.where(stamp.good, raw - background['img'], np.nan)
    fit = fit_sersic_shape(sub, stamp.sigma, stamp.cx, stamp.cy,
                           stamp.pixscale, seeing)
    if not fit['success']:
        print("  WARNING shape fit did not converge cleanly; inspect the QA")
    if fit['n'] >= SERSIC_N_MAX - 0.05:
        print(f"  WARNING fitted n={fit['n']:.2f} sits at the fit bound")
    pa_deg = pa_east_of_north(stamp.wcs, fit['xc'], fit['yc'], fit['theta'])
    shape_sky = dict(n=fit['n'], reff_arcsec=fit['reff_arcsec'],
                     ellip=fit['ellip'], pa_deg=pa_deg)
    origin = {'source': f"fit on {shape_product.instrument}_{shape_product.band} "
                        f"(redchi2 {fit['redchi2']:.2f})",
              'band': f"{shape_product.instrument}_{shape_product.band}",
              'assumed_seeing_arcsec': seeing,
              'redchi2': round(fit['redchi2'], 3)}
    return shape_sky, origin


def image_fetch_sources(products) -> dict[str, str]:
    """Each band's FETCHSRC stamp, read back from the image it measured.

    Read from the file rather than tracked through the call, so a cached
    image reports the route that actually produced it and not the route
    this run would have taken.
    """
    sources = {}
    for product in products or []:
        try:
            with fits.open(product.path) as hdul:
                stamp = hdul[0].header.get('FETCHSRC')
        except Exception:
            stamp = None
        sources[f"{product.instrument}_{product.band}"] = stamp
    return sources


def measure_sidecar_payload(
        *,
        coord: SkyCoord,
        label: str,
        target_name: str | None,
        instruments: list[str],
        mode: str,
        aperture_arcsec: float,
        cutout_arcsec: float,
        shape_sky: dict | None,
        shape_origin: dict | None,
        scene: dict,
        registry_path: str | None,
        registry_update: bool,
        recipe_snapshot: dict,
        legacy_dr: str,
        legacy_bricks: bool,
        legacy_route: str,
        hst_proposal_id: str | None,
        measurements: list[dict],
        image_sources: dict[str, str] | None = None,
) -> dict:
    """Caller-supplied half of the _measured.csv sidecar.

    Split out so the payload can be asserted without running a measurement:
    write_sidecar supplies the automatic fields, and everything else is
    decided here. A key that is built but never written -- the failure mode
    behind the missing hst_proposal_id -- is only detectable at this seam.

    Returns
    -------
    payload : dict
        Passed verbatim to provenance.write_sidecar.
    """
    return {
        "kind": f"{mode}_photometry",
        "target": {"name": target_name, "label": label,
                   "ra_deg": float(coord.ra.deg), "dec_deg": float(coord.dec.deg)},
        "instruments": instruments,
        "mode": mode,
        "aperture_arcsec": aperture_arcsec,
        "cutout_arcsec": cutout_arcsec,
        "sersic_shape": ({**shape_sky, **(shape_origin or {})} if shape_sky
                         else ({'source': 'reference-band refit'}
                               if mode == 'sersic' else None)),
        "scene": {
            "n_catalog_rows": int(len(scene['cat'])),
            "n_confirmed_stars": int(len(scene['stars'])),
            "patches": sorted(scene['patches'].keys()),
            "registry_path": str(registry_path) if registry_path else None,
            "registry_updated": bool(registry_update),
            "recipe": recipe_snapshot,
        },
        # 'route' is what was ASKED for; image_sources below is what
        # actually answered. Under 'auto' those differ exactly when a
        # service was down, which is the case worth being able to find.
        "legacy": {"dr": legacy_dr, "bricks": legacy_bricks,
                   "route": legacy_route}
                  if 'legacy' in instruments else None,
        # Which service served each band's pixels. A provider can have
        # several routes whose framing differs, and the rotation picks by
        # what was reachable at fetch time -- so without this the record
        # cannot say what a published flux was measured on, and once the
        # image cache is cleared the question is unanswerable.
        "image_sources": image_sources or {},
        # remeasure.reconstruct replays the fetch options so a rebuild
        # reads the same pixels the fit solved on; an unrecorded program
        # restriction would silently refetch a different HST mosaic.
        "hst_proposal_id": hst_proposal_id if 'hst' in instruments else None,
        "per_band": {f"{m['instrument']}_{m['band']}": m['witness']
                     for m in measurements},
    }


def run_measure(
        coord: SkyCoord,
        label: str,
        out_dir: str | Path,
        *,
        instruments: list[str],
        mode: str = 'aperture',
        bands: list[str] | None = None,
        aperture_arcsec: float = 12.0,
        cutout_arcsec: float = 120.0,
        scene_aperture_arcsec: float | None = None,
        sky_rmin_arcsec: float | None = None,
        rgrid: list[float] | None = None,
        sersic_from: str | None = None,
        sersic_params: list[float] | None = None,
        sersic_seeing: float | None = None,
        registry_path: str | None = None,
        registry_update: bool = False,
        pin_by_band: dict | None = None,
        write_outputs: bool = True,
        qa_dir: str | Path | None = None,
        dump_arrays: bool = False,
        legacy_dr: str = LEGACY_DR_DEFAULT,
        legacy_bricks: bool = False,
        legacy_route: str = ROUTE_AUTO,
        hst_proposal_id: str | None = None,
        target_name: str | None = None,
) -> pd.DataFrame:
    """Fetch images from the requested providers and measure every band.

    Every band runs through the scene engine: survey-catalog components,
    measured-star subtraction, a joint amplitude(+shape) solve against a
    clipped-bin-mean plane background, then mask, twin fill, and the curve
    of growth. Bands are measured per instrument, reference band first.

    Parameters
    ----------
    coord : SkyCoord
        Target position (the forced aperture center).
    label : str
        Output stem.
    out_dir : str or Path
        Galaxy directory; images cache under <out_dir>/Photometry/<Inst>/,
        and an optional patches file is read from <out_dir>/patches.json.
    instruments : list[str]
        Provider names from images.IMAGE_PROVIDERS.
    mode : str
        'aperture' (curve-of-growth aperture flux) or 'sersic' (the
        fitted target model's flux -- forced photometry through the same
        scene fit). [default: 'aperture']
    bands : list[str], optional
        Band subset applied to every provider. [default: provider defaults]
    aperture_arcsec : float
        Aperture radius. [default: 12.0]
    cutout_arcsec : float
        Stamp width. [default: 120]
    scene_aperture_arcsec : float, optional
        Aperture the SCENE is built at -- the target-shred rule and the
        star zone scope to it -- while aperture_arcsec only integrates.
        [default: aperture_arcsec]
    sky_rmin_arcsec : float, optional
        Target/sky boundary override (recipe.BG_RMIN_AS): the radius
        beyond which the background is estimated, and inside which no
        pixel votes on it. The 15" default is survey-galaxy sized; a
        compact source on an HST mosaic needs a few arcsec instead.
        Scoped to this call and recorded in the sidecar's recipe
        snapshot. [default: the recipe constant]
    rgrid : list[float], optional
        Curve-of-growth radii override.
    sersic_from : str, optional
        Sersic mode: pin the target shape to a fit on this band
        ('z' or 'Legacy_z') instead of the standard per-instrument refit.
    sersic_params : list of float, optional
        Sersic mode: explicit shape [n, axis_ratio(a/b), pa_deg(E of N),
        reff_arcsec] -- pins the target profile in every band.
    sersic_seeing : float, optional
        PSF FWHM (arcsec) assumed by the --sersic-from shape fit.
    registry_path : str, optional
        Cross-field registry to consume (solved shared sources become
        frozen components).
    registry_update : bool
        Also write this galaxy's solved seats back to the registry.
    pin_by_band : dict, optional
        Reconstruction hook: {band_key: pin} rebuilds each band from a
        stored fit instead of solving (see measure.solve.pinned_fit). A
        pinned band is treated as self-contained, so no reference/transfer
        state is threaded through it.
    write_outputs : bool
        False suppresses every product -- no table, no sidecar, no coverage
        report, no growth curves -- so a re-report cannot touch the
        science-aperture files. QA figures are still written when qa_dir is
        given. The frame is still returned. [default: True]
    qa_dir : str or Path, optional
        Send QA figures here instead of <Inst>/QA/, so a reconstruction's
        figures land in their own scoped directory.
    dump_arrays : bool
        Write per-band array bundles under <Inst>/QA/ (debug).
    legacy_dr : str
        Legacy release for the image provider and scene catalog.
        [default: LEGACY_DR_DEFAULT]
    legacy_bricks : bool
        Fetch NERSC bricks (image + invvar) instead of viewer cutouts.
    hst_proposal_id : str, optional
        Restrict the HST image provider to one program.
    target_name : str, optional
        Original name string for the sidecar.

    Returns
    -------
    measured_df : pd.DataFrame
        One row per measured band (also written to CSV when non-empty).
    """
    unknown = [inst for inst in instruments if inst not in IMAGE_PROVIDERS]
    if unknown:
        raise ValueError(f"unknown image provider(s) {unknown}; "
                         f"known: {sorted(IMAGE_PROVIDERS)}")
    if registry_update and registry_path is None:
        raise ValueError("--registry-update needs --registry PATH")

    phot_dir = Path(out_dir) / "Photometry"
    phot_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nTarget: RA={coord.ra.deg:.6f}, Dec={coord.dec.deg:+.6f}  "
          f"(aperture {aperture_arcsec:g}\", scene engine)\n")

    results: list[ProviderResult] = []
    measurements: list[dict] = []
    rows: list[dict] = []
    rgrid_arr = (np.unique(np.asarray(rgrid, dtype=float)) if rgrid
                 else recipe.DEFAULT_RGRID)
    if not rgrid_arr.min() <= aperture_arcsec <= rgrid_arr.max():
        raise ValueError(
            f"--aperture {aperture_arcsec:g}\" lies outside the "
            f"curve-of-growth grid [{rgrid_arr.min():g}, "
            f"{rgrid_arr.max():g}]\"; pass --radii covering it")

    scene_ap = (aperture_arcsec if scene_aperture_arcsec is None
                else scene_aperture_arcsec)

    # Every measure module reads recipe.BG_RMIN_AS at call time; scope the
    # override to this call so it cannot leak into the next run.
    with recipe.sky_floor(sky_rmin_arcsec):
        # Phase 1 -- fetch every provider's images.
        fetched_products: list[tuple[str, list[ImageProduct]]] = []
        for name in instruments:
            print(f"=== {name} images ===")
            cache_dir = phot_dir / INSTRUMENT_DIRS.get(name, name)
            fetch = IMAGE_PROVIDERS[name]
            options: dict = {'bands': bands, 'size_arcsec': cutout_arcsec,
                             'cache_dir': cache_dir}
            if name == 'legacy':
                options.update(dr=legacy_dr, use_bricks=legacy_bricks,
                               route=legacy_route)
            if name == 'cfht':
                options.update(aperture_arcsec=aperture_arcsec)
            if name == 'hst' and hst_proposal_id:
                options.update(proposal_id=hst_proposal_id)
            try:
                fetched = fetch(coord, **options)
            except Exception as e:
                fetched = ProviderResult(provider=name, status=STATUS_ERROR,
                                         message=f"{type(e).__name__}: {e}")
            if isinstance(fetched, ProviderResult):
                results.append(fetched)
                print(f"  {fetched.status}: {fetched.message}")
            else:
                fetched_products.append((name, fetched))
                print(f"  {len(fetched)} band image(s) ready")
        print()

        # Nothing to measure: report and stop before the scene queries --
        # a run with zero images must not spend TAP calls building a scene
        # no band will ever consume.
        if not fetched_products:
            print("No images fetched from any provider; nothing to measure.")
            print("Provider summary:")
            print_coverage_summary(results)
            write_coverage_report(results, phot_dir / "coverage_measure.json")
            return rows_to_frame([])

        # Phase 2 -- sersic mode with an explicit shape request: resolve the
        # one sky shape every band pins the target to. Without a request the
        # target shape is the standard per-instrument reference-band refit.
        shape_sky = None
        shape_origin = None
        if mode == 'sersic' and (sersic_params is not None
                                 or sersic_from is not None):
            all_products = [p for _, products in fetched_products for p in products]
            shape_sky, shape_origin = _resolve_shape(
                all_products, coord, sersic_from=sersic_from,
                sersic_params=sersic_params,
                cutout_half_arcsec=cutout_arcsec / 2.0,
                sersic_seeing=sersic_seeing)
            print(f"Forced shape: n={shape_sky['n']:.2f}, "
                  f"reff={shape_sky['reff_arcsec']:.2f}\", "
                  f"ellip={shape_sky['ellip']:.2f}, PA={shape_sky['pa_deg']:.1f} deg "
                  f"({shape_origin['source']})\n")
        elif mode == 'sersic':
            print("Forced shape: per-instrument reference-band refit\n")

        # Phase 3 -- scene inputs, once per galaxy: the survey catalog and
        # confirmed stars (cache-first under Photometry/scene/), the optional
        # patches file, and the cross-field registry.
        scene = prepare_scene(coord, phot_dir=phot_dir, out_dir=out_dir,
                              aperture_arcsec=scene_ap,
                              cutout_half_arcsec=cutout_arcsec / 2.0,
                              legacy_dr=legacy_dr, registry_path=registry_path)
        print()

        # Phase 4 -- measure every band, reference band first per instrument.
        caches: dict = {}
        references: dict[str, dict] = {}
        for name, products in fetched_products:
            cache_dir = phot_dir / INSTRUMENT_DIRS.get(name, name)
            provider_rows: list[dict] = []
            measured_bands: list[str] = []
            demoted_bands: list[str] = []
            failed_bands: list[dict] = []
            for product in order_bands(products):
                band_key = f"{product.instrument}_{product.band}"
                pin = pin_by_band.get(band_key) if pin_by_band else None
                try:
                    measurement, new_ref = measure_band(
                        product, coord, scene,
                        None if pin else references.get(product.instrument),
                        caches,
                        aperture_arcsec=aperture_arcsec,
                        cutout_half_arcsec=cutout_arcsec / 2.0,
                        rgrid=rgrid_arr,
                        scene_aperture_arcsec=scene_ap,
                        target_shape=shape_sky if mode == 'sersic' else None,
                        registry_update=registry_update,
                        pin=pin,
                        dump_dir=cache_dir / "QA" if dump_arrays else None)
                    if new_ref is not None:
                        references[product.instrument] = new_ref
                    row = measurement_to_row(measurement, mode=mode)
                    qa_target = (Path(qa_dir) if qa_dir is not None
                                 else (cache_dir / "QA" if write_outputs else None))
                    figure = (qa_scene_figure(measurement, qa_target)
                              if qa_target is not None else None)
                except ApertureCoverageError as e:
                    # The image exists but the aperture is off its footprint:
                    # honest no_coverage, not a measurement of zero.
                    print(f"  {product.instrument} {product.band}: "
                          f"no_coverage -- {e}")
                    demoted_bands.append(f"{product.band} "
                                         f"(coverage {e.coverage:.2f})")
                    continue
                except Exception as e:
                    print(f"  {product.instrument} {product.band} FAILED: "
                          f"{type(e).__name__}: {e}")
                    failed_bands.append({"band": product.band,
                                         "error": type(e).__name__,
                                         "message": str(e)})
                    continue
                measurements.append(measurement)
                provider_rows.append(row)
                measured_bands.append(product.band)
                qa_note = f"; QA {figure.name}" if figure else ""
                print(f"  {product.instrument} {product.band}: "
                      f"{row['flux_uJy']:.1f} +/- "
                      f"{measurement['flux_err_ujy']:.1f} uJy "
                      f"({measurement['err_model']}{qa_note})")
            rows.extend(provider_rows)
            pieces = []
            if measured_bands:
                pieces.append(f"measured bands: {', '.join(measured_bands)}")
            if demoted_bands:
                pieces.append(f"aperture off footprint: {', '.join(demoted_bands)}")
            if failed_bands:
                pieces.append("failed: " + ", ".join(
                    f"{f['band']} ({f['error']})" for f in failed_bands))
            if measured_bands:
                status = STATUS_OK
            elif demoted_bands:
                status = STATUS_NO_COVERAGE
            else:
                status = STATUS_ERROR
                pieces.append("fetched images but every measurement failed")
            # A band that raised leaves the table one row short while the
            # provider still reports ok. Recording the absent bands as data
            # -- not only as console text -- is what makes the shortfall
            # answerable after the run.
            results.append(ProviderResult(
                provider=name, status=status, rows=provider_rows,
                message="; ".join(pieces),
                meta={"measured_bands": list(measured_bands),
                      "demoted_bands": list(demoted_bands),
                      "failed_bands": list(failed_bands)}))
            print()

        if registry_update:
            save_registry(scene['registry'], registry_path)
            print(f"registry updated: {registry_path}\n")

        measured_df = rows_to_frame(rows)
        absent = absent_bands(results)
        measured_df.attrs['absent_bands'] = absent

        print("Provider summary:")
        print_coverage_summary(results)
        if absent['demoted'] or absent['failed']:
            print("\nBands requested but ABSENT from the table:")
            for band in absent['demoted']:
                print(f"  no_coverage  {band}")
            for band in absent['failed']:
                print(f"  FAILED       {band}")
        if write_outputs:
            write_coverage_report(results, phot_dir / "coverage_measure.json")

        if measured_df.empty:
            print("\nNo bands measured.")
            return measured_df

        # Reconstruction (pinned) re-reports fluxes without touching the
        # science-aperture products: no growth curves, no table, no sidecar.
        if not write_outputs:
            return measured_df

        plot_growth_curves(measurements, phot_dir / "QA")
        out_csv = phot_dir / f"{label}_measured.csv"
        measured_df.to_csv(out_csv, index=False)
        write_sidecar(out_csv, measure_sidecar_payload(
            coord=coord, label=label, target_name=target_name,
            instruments=instruments, mode=mode,
            aperture_arcsec=aperture_arcsec, cutout_arcsec=cutout_arcsec,
            shape_sky=shape_sky, shape_origin=shape_origin,
            scene=scene,
            registry_path=registry_path, registry_update=registry_update,
            recipe_snapshot=recipe.snapshot(),
            legacy_dr=legacy_dr, legacy_bricks=legacy_bricks,
            legacy_route=legacy_route,
            hst_proposal_id=hst_proposal_id,
            measurements=measurements,
            image_sources=image_fetch_sources(
                [p for _, fetched in fetched_products for p in fetched])))
        print(f"\nSaved {len(measured_df)} measured bands to: {out_csv}")
        print(measured_df.to_string(index=False))

        return measured_df


# ------------------------------------
# SPHEREx driver
# ------------------------------------
def run_spherex(
        coord: SkyCoord,
        label: str,
        out_dir: str | Path,
        *,
        model: str = 'sersic',
        sersic_params: list[float] | None = None,
        sersic_from: str | None = None,
        sersic_seeing: float | None = None,
        bkg_size: float = 15.0,
        mjd_range: list[float] | None = None,
        poll: float = 5.0,
        timeout: float = 10800.0,
        cutout_arcsec: float = 120.0,
        legacy_dr: str = LEGACY_DR_DEFAULT,
        target_name: str | None = None,
        use_deep: bool = False,
):
    """Fetch the raw SPHEREx spectrophotometry table for the target.

    Parameters
    ----------
    coord : SkyCoord
        Resolved target position; the IRSA request carries this only.
    label : str
        Output stem, recorded in the table's sidecar.
    out_dir : str or Path
        Galaxy directory; the table lands in <out_dir>/Photometry/SPHEREx/.
    model : str
        'sersic' (elliptical forced model) or 'psf' (point source; carries
        a chromatic bias for extended sources).
    sersic_params : list of float, optional
        [n, axis_ratio(a/b), pa_deg, reff_arcsec] -- explicit shape.
    sersic_from : str, optional
        Fit the shape on this band's image instead of the default Tractor
        catalog lookup ('Legacy_z' fetches the Legacy z image; plain 'z'
        assumes Legacy). [default when model='sersic' and no params: the
        ls_dr9/dr10.tractor shape, falling back to a Legacy z image fit
        when the lookup yields nothing usable]
    sersic_seeing : float, optional
        PSF FWHM of the shape-fit band (see run_measure).
    bkg_size : float
        The IRSA forced-photometry tool's BKG_REGION_SIZE, in pixels; the
        current tool ignores it. [default: 15]
    mjd_range : [float, float], optional
        Restrict to visits in this MJD window (the IRSA workaround for
        broken-metadata epochs).
    poll : float
        Job poll interval in seconds. [default: 5.0]
    timeout : float
        Job timeout in seconds. IRSA queues a spectrophotometry job for
        ~30 minutes and the extraction itself can run an hour, so the
        default is deliberately far above a healthy job's wall time --
        it is a backstop, not a schedule. [default: 10800.0]
    cutout_arcsec : float
        Stamp width for a --sersic-from shape fit. [default: 120]
    legacy_dr : str
        Legacy Surveys data release for the Tractor shape lookup and any
        shape-fit image. [default: LEGACY_DR_DEFAULT]
    target_name : str, optional
        Original name string, recorded in the table's sidecar. The IRSA
        request carries a position only, so no name reaches the query.

    Returns
    -------
    result : ProviderResult
        ok with the table path, or error with the manual-GUI recipe.
    """
    from . import spherex as spherex_mod
    from .catalogs.legacy import query_shape

    print(f"\nTarget: RA={coord.ra.deg:.6f}, Dec={coord.dec.deg:+.6f}  "
          f"(SPHEREx {model} model)\n")

    tool_model = None
    shape_origin = None
    if model == 'sersic':
        shape_sky = origin = None
        if sersic_params is not None:
            shape_sky, origin = _resolve_shape(
                [], coord, sersic_from=None, sersic_params=sersic_params,
                cutout_half_arcsec=cutout_arcsec / 2.0)
        elif sersic_from is None:
            # Default: the Tractor catalog shape. A wrong shape poisons an
            # irreplaceable raw table, so a failed lookup ABORTS rather
            # than silently substituting the PSF-degenerate image fit --
            # a service outage must never change which shape convention
            # the extraction ran under.
            try:
                looked = query_shape(coord, dr=legacy_dr)
            except Exception as e:
                message = (f"Tractor shape lookup failed: {e} -- aborting; "
                           f"re-run later, or pass an explicit shape "
                           f"(--sersic-params), fit one deliberately "
                           f"(--sersic-from z), or use --model psf")
                print(f"  [spherex] {message}")
                return ProviderResult(provider='spherex', status=STATUS_ERROR,
                                      message=message)
            if looked is None:
                message = ("no usable extended Tractor shape at this "
                           "position -- pass --sersic-params, fit a band "
                           "with --sersic-from, or use --model psf")
                print(f"  [spherex] {message}")
                return ProviderResult(provider='spherex', status=STATUS_ERROR,
                                      message=message)
            shape_sky, origin = looked
        if shape_sky is None:
            spec = sersic_from
            instrument = spec.split('_')[0].lower() if '_' in spec else 'legacy'
            if instrument not in IMAGE_PROVIDERS:
                raise ValueError(f"--sersic-from {spec!r}: unknown instrument "
                                 f"{instrument!r}; known: {sorted(IMAGE_PROVIDERS)}")
            band = spec.split('_')[-1]
            cache_dir = (Path(out_dir) / "Photometry"
                         / INSTRUMENT_DIRS.get(instrument, instrument))
            options: dict = {'bands': (band,), 'size_arcsec': cutout_arcsec,
                             'cache_dir': cache_dir}
            if instrument == 'legacy':
                options.update(dr=legacy_dr)
            fetched = IMAGE_PROVIDERS[instrument](coord, **options)
            if isinstance(fetched, ProviderResult):
                raise RuntimeError(f"could not fetch the shape-fit image: "
                                   f"{fetched.message}")
            shape_sky, origin = _resolve_shape(
                fetched, coord, sersic_from=band, sersic_params=None,
                cutout_half_arcsec=cutout_arcsec / 2.0,
                sersic_seeing=sersic_seeing)
        print(f"Forced shape: n={shape_sky['n']:.2f}, "
              f"reff={shape_sky['reff_arcsec']:.2f}\", "
              f"ellip={shape_sky['ellip']:.2f}, PA={shape_sky['pa_deg']:.1f} deg "
              f"({origin['source']})\n")
        tool_model = spherex_mod.sersic_from_shape(shape_sky)
        shape_origin = origin['source']

    result = spherex_mod.fetch(coord, out_dir=out_dir, model=tool_model,
                               bkg_region_size=bkg_size,
                               mjd_range=tuple(mjd_range) if mjd_range else None,
                               poll=poll, timeout=timeout,
                               shape_origin=shape_origin,
                               label=label, target_name=target_name,
                               use_deep=use_deep)
    print(f"\n  spherex {result.status}: {result.message}")
    return result


# ------------------------------------
# Table discovery, shared by the report verbs
# ------------------------------------
def _resolve_label(label: str | None, phot_dir: Path) -> str:
    """The output stem, inferred from the tables on disk when not given.

    Both report verbs (sed, overlay) read whatever tables a galaxy already
    has, so both need the same inference and the same refusal: a directory
    holding more than one stem is ambiguous, and guessing would silently
    report the wrong galaxy.
    """
    if label is not None:
        return label
    stems = {p.name.rsplit('_', 1)[0]
             for p in list(phot_dir.glob("*_catalog.csv"))
             + list(phot_dir.glob("*_measured.csv"))}
    if len(stems) != 1:
        raise ValueError(f"cannot infer --label in {phot_dir}: "
                         f"found stems {sorted(stems)}")
    return stems.pop()


# ------------------------------------
# Combined SED plot
# ------------------------------------
def run_sed(label: str | None, out_dir: str | Path, *,
            spherex: bool = False) -> Path | None:
    """Combined SED figure from whatever schema tables exist in out_dir.

    Every table's rows land on one axis, so the figure warns when they do
    not share one dered_applied state (see dered.py: only the catalog
    table is ever dereddened).

    Parameters
    ----------
    label : str, optional
        Output stem; inferred when exactly one <stem>_catalog.csv or
        <stem>_measured.csv family exists.
    out_dir : str or Path
        Galaxy directory.
    spherex : bool
        Draw the SPHEREx spectrophotometry under the broadbands and write
        <label>_spherex_sed.png. A separate file, not a replacement: the
        broadband-only figure stays the one every galaxy already carries.
        Refuses rather than writing a SPHEREx-named figure with no
        SPHEREx in it. [default: False]

    Returns
    -------
    figure_path : Path or None
        The written PNG, or None when nothing was found to plot.
    """
    from .qa import plot_sed
    from .spherex import find_table

    phot_dir = Path(out_dir) / "Photometry"
    label = _resolve_label(label, phot_dir)

    spherex_frame = None
    if spherex:
        table = find_table(phot_dir / "SPHEREx")
        if table is None:
            print(f"  [sed] no sidecar-backed SPHEREx table under "
                  f"{phot_dir / 'SPHEREx'}; nothing written")
            return None
        spherex_frame = pd.read_csv(table)
        print(f"  [sed] SPHEREx from {table.name} "
              f"({len(spherex_frame)} visits)")

    frames = {}
    for kind in ("catalog", "measured"):
        path = phot_dir / f"{label}_{kind}.csv"
        if path.exists():
            frames[kind] = pd.read_csv(path)
    if not frames and spherex_frame is None:
        print(f"  [sed] no tables for {label!r} in {phot_dir}")
        return None

    # Only run_catalogs ever dereddens (dered.py), so --dered leaves the
    # measured table as-measured; drawn together the two frames then put
    # corrected and uncorrected fluxes on one axis, and nothing in the
    # figure itself shows it.
    scales = {f"{label}_{kind}.csv": sorted({bool(v) for v in
                                             frame['dered_applied']})
              for kind, frame in frames.items() if 'dered_applied' in frame}
    if len({state for states in scales.values() for state in states}) > 1:
        detail = "; ".join(
            f"{name} dered_applied={'/'.join(str(s) for s in states)}"
            for name, states in sorted(scales.items()))
        print(f"  [sed] WARNING {detail} -- the plotted fluxes are NOT on a "
              f"common extinction scale")

    stem = f"{label}_spherex_sed.png" if spherex else f"{label}_sed.png"
    out = plot_sed(frames, phot_dir / stem,
                   title=f"{label} + SPHEREx" if spherex else label,
                   spherex=spherex_frame)
    print(f"  [sed] wrote {out}")
    return out


# ------------------------------------
# Catalog-position overlay
# ------------------------------------
def run_overlay(
        label: str | None,
        out_dir: str | Path,
        *,
        zoom_arcsec: float = 5.0,
        context_arcsec: float = 15.0,
        wcs_from: str | None = None,
        dpi: int = 200,
) -> Path | None:
    """Overlay the tables' matched positions on the HAP color composite.

    The positional counterpart to run_sed: same table discovery, but it
    plots where each provider matched rather than what it measured.

    Parameters
    ----------
    label : str, optional
        Output stem; inferred when exactly one table family exists.
    out_dir : str or Path
        Galaxy directory.
    zoom_arcsec, context_arcsec : float
        Panel half-widths in arcsec. [default: 5 and 15]
    wcs_from : str, optional
        Local FITS on the composite's drizzle grid, instead of fetching
        the ~380 MB detection mosaic for its WCS. A path naming no file
        refuses rather than reinstating the download.
    dpi : int
        Figure resolution. [default: 200]

    Returns
    -------
    figure_path : Path or None
        The written PNG, or None when no tables, no HAP composite, or a
        wcs_from that names no file.
    """
    from .overlay import build

    phot_dir = Path(out_dir) / "Photometry"
    label = _resolve_label(label, phot_dir)

    # Both tables describe one target, so they share one panel pair --
    # the point of the figure is seeing every provider's match together.
    found = [pd.read_csv(phot_dir / f"{label}_{kind}.csv")
             for kind in ("catalog", "measured")
             if (phot_dir / f"{label}_{kind}.csv").exists()]
    if not found:
        print(f"  [overlay] no tables for {label!r} in {phot_dir}")
        return None
    tables = {label: pd.concat(found, ignore_index=True)}

    out = build(tables, phot_dir / f"{label}_overlay.png",
                phot_dir / INSTRUMENT_DIRS.get('hst', 'HST'),
                zoom_arcsec=zoom_arcsec, context_arcsec=context_arcsec,
                wcs_from=wcs_from, dpi=dpi)
    if out is not None:
        print(f"  [overlay] wrote {out}")
    return out


# ------------------------------------
# Full run: catalogs -> measurement -> optional SPHEREx -> SED plot
# ------------------------------------
def run_all(
        coord: SkyCoord,
        label: str,
        out_dir: str | Path,
        *,
        skip: list[str] | None = None,
        catalogs: list[str] | None = None,
        images: list[str] | None = None,
        radius_arcsec: float = 2.0,
        dered: bool = False,
        mode: str = 'aperture',
        bands: list[str] | None = None,
        aperture_arcsec: float = 12.0,
        cutout_arcsec: float = 120.0,
        sky_rmin_arcsec: float | None = None,
        rgrid: list[float] | None = None,
        sersic_from: str | None = None,
        sersic_seeing: float | None = None,
        registry_path: str | None = None,
        registry_update: bool = False,
        spherex_model: str = 'off',
        spherex_bkg_size: float = 15.0,
        spherex_mjd_range: list[float] | None = None,
        spherex_timeout: float = 10800.0,
        sersic_params: list[float] | None = None,
        legacy_dr: str = LEGACY_DR_DEFAULT,
        legacy_bricks: bool = False,
        legacy_route: str = ROUTE_AUTO,
        hst_proposal_id: str | None = None,
        target_name: str | None = None,
) -> dict[str, str]:
    """Run every stage for one galaxy.

    Catalogs -> images + scene measurement -> SPHEREx (opt-in) -> combined
    SED plot, with per-provider graceful fallback.

    Stages are isolated: a stage that dies (a scene-catalog outage, a
    SPHEREx shape abort) is recorded and the remaining stages still
    run, so one failure cannot cost a batch galaxy its other products.
    A measure death that precedes the stage's own coverage report
    leaves an error entry in coverage_measure.json; a report the stage
    already wrote is never overwritten.

    Parameters
    ----------
    skip : list[str], optional
        Provider names to leave out (catalog and image registries share
        names where they overlap).
    spherex_model : str
        'off' (default), 'psf', or 'sersic' (with sersic_params).
    spherex_bkg_size : float
        Background estimation region, pixels. [default: 15.0]
    spherex_mjd_range : list of float, optional
        Visit window for the extraction. Epochs with broken file metadata
        kill jobs server-side, and restricting to a known-good window is
        the IRSA-documented workaround -- a sweep that cannot set one
        cannot avoid that failure. [default: None]
    spherex_timeout : float
        Extraction job timeout, seconds. [default: 10800.0]
    sersic_params, sersic_from, sersic_seeing
        The shape declaration, shared by the measurement stage's sersic
        mode and the SPHEREx extraction -- one shape per galaxy, not two.
        Left unset, each stage keeps its OWN default: the measurement
        refits the target on its reference band, SPHEREx looks the shape up
        in the Tractor catalog.
    Other parameters as in run_catalogs / run_measure. Every flag the measure
    verb exposes is forwarded; run_measure's reconstruction hooks
    (scene_aperture_arcsec, pin_by_band, write_outputs, qa_dir, dump_arrays)
    are not exposed here.

    Returns
    -------
    failures : dict
        Stage name -> detail for every stage that failed (an exception,
        or a SPHEREx error status); empty when everything succeeded.
        The run verb exits nonzero on a non-empty return.
    """
    catalog_set = select_providers(CATALOG_PROVIDERS, catalogs, skip)
    image_set = select_providers(IMAGE_PROVIDERS, images, skip)
    failures: dict[str, str] = {}

    print("\n===== catalogs =====")
    if not catalog_set:
        print("no catalog providers selected; stage skipped")
    else:
        try:
            run_catalogs(coord, label, out_dir, instruments=catalog_set,
                         radius_arcsec=radius_arcsec, legacy_dr=legacy_dr,
                         dered=dered, target_name=target_name)
        except Exception as e:
            failures['catalogs'] = f"{type(e).__name__}: {e}"
            print(f"catalogs stage FAILED: {failures['catalogs']}")

    print("\n===== images + measurement =====")
    coverage_path = Path(out_dir) / "Photometry" / "coverage_measure.json"
    before = coverage_path.stat().st_mtime if coverage_path.exists() else None
    if not image_set:
        print("no image providers selected; stage skipped")
    else:
        try:
            run_measure(coord, label, out_dir, instruments=image_set,
                        mode=mode, bands=bands,
                        aperture_arcsec=aperture_arcsec,
                        cutout_arcsec=cutout_arcsec,
                        sky_rmin_arcsec=sky_rmin_arcsec,
                        rgrid=rgrid,
                        sersic_from=sersic_from,
                        sersic_params=sersic_params,
                        sersic_seeing=sersic_seeing,
                        registry_path=registry_path,
                        registry_update=registry_update,
                        legacy_dr=legacy_dr, legacy_bricks=legacy_bricks,
                        legacy_route=legacy_route,
                        hst_proposal_id=hst_proposal_id,
                        target_name=target_name)
        except Exception as e:
            failures['measure'] = f"{type(e).__name__}: {e}"
            print(f"measure stage FAILED: {failures['measure']}")
            after = (coverage_path.stat().st_mtime if coverage_path.exists()
                     else None)
            if after == before:
                coverage_path.parent.mkdir(parents=True, exist_ok=True)
                write_coverage_report([ProviderResult(
                    provider='measure', status=STATUS_ERROR,
                    message=failures['measure'])], coverage_path)

    if spherex_model != 'off':
        print("\n===== SPHEREx =====")
        try:
            result = run_spherex(coord, label, out_dir, model=spherex_model,
                                 sersic_params=sersic_params,
                                 sersic_from=sersic_from,
                                 sersic_seeing=sersic_seeing,
                                 bkg_size=spherex_bkg_size,
                                 mjd_range=spherex_mjd_range,
                                 timeout=spherex_timeout,
                                 cutout_arcsec=cutout_arcsec,
                                 legacy_dr=legacy_dr,
                                 target_name=target_name)
        except Exception as e:
            failures['spherex'] = f"{type(e).__name__}: {e}"
            print(f"SPHEREx stage FAILED: {failures['spherex']}")
        else:
            if result.status == STATUS_ERROR:
                failures['spherex'] = result.message or STATUS_ERROR

    print("\n===== SED =====")
    try:
        run_sed(label, out_dir)
    except Exception as e:
        failures['sed'] = f"{type(e).__name__}: {e}"
        print(f"SED stage FAILED: {failures['sed']}")

    if failures:
        print("\nStage failures:")
        for stage, detail in failures.items():
            print(f"  {stage}: {detail}")
    return failures
