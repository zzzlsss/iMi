"""Data shared by every visitor to iMi.

`panel serve` runs IceAge_visualisation_app.py again for each new browser
tab, so anything loaded inside that script is loaded once per visitor.
Python imports a module only once per server process, though, so the
catalogues, images and derived grids loaded here are held in memory once
and shared by every session.

Everything returned from here is shared: treat it as read-only. Copy a
DataFrame (`.copy()`) before adding columns to it. NumPy arrays are marked
read-only, so writing to one raises an error instead of silently changing
it for everyone.
"""
from functools import lru_cache
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from astropy.wcs import WCS  # noqa: F401  (needed for unpickling WCS objects)
from scipy.interpolate import griddata

warnings.filterwarnings("ignore", category=UserWarning, module='astropy')

# ============================================================================
# IceAge (JWST GO 1309) demonstration images. Each filter is a downsampled
# image (.npy, row 0 = top) plus its WCS (.pkl) in DATA_DIR, named
# IA_<filter>_img_data.npy and IA_<filter>_WCS.pkl. All filters share one
# grid. Any filter whose files are present appears in the dropdown.
#
# These are quick-look combinations of the two per-observation mosaics of
# each filter, for display only; the science data are the per-observation
# JWST pipeline products.
# ============================================================================
DATA_DIR = Path(__file__).resolve().parent / "IceAge_Original_Data"
CATALOGUE_PATH = DATA_DIR / "Smith2025_Data_public.pkl"
IA_CATALOGUE_PATH = DATA_DIR / "IA_science_catalogue_public.pkl"
# Herschel Gould Belt Survey N(H2) map of Cha I (18.2" resolution; Andre et
# al. 2010, Alves de Oliveira et al. 2014), resampled onto the image grid.
H2_MAP_PATH = DATA_DIR / "HGBS_ChaI_H2_column_density.npz"
# N(H2) contour levels (cm^-2). Across the field the map runs from 1.4e21 to
# 7.8e22; the Smith+2025 sources sit between 6e21 and 4.5e22, so the levels
# are densest there.
H2_CONTOUR_LEVELS = (3e21, 5e21, 7e21, 1e22, 1.5e22, 2e22, 2.5e22,
                     3e22, 3.5e22, 4e22, 5e22, 6e22)
ICEAGE_FILTERS = ["F140M", "F150W", "F182M", "F200W", "F410M", "F430M"]


def _find_filter_files(filter_name):
    img = DATA_DIR / f"IA_{filter_name}_img_data.npy"
    wcs = DATA_DIR / f"IA_{filter_name}_WCS.pkl"
    if img.exists() and wcs.exists():
        return {"img": img, "wcs": wcs}
    return None


JWST_FILTERS = {f: files for f in ICEAGE_FILTERS
                if (files := _find_filter_files(f)) is not None}
AVAILABLE_FILTERS = list(JWST_FILTERS)
if not AVAILABLE_FILTERS:
    raise FileNotFoundError(f"No IceAge image mosaics found in {DATA_DIR}")
DEFAULT_FILTER = "F410M" if "F410M" in AVAILABLE_FILTERS else AVAILABLE_FILTERS[0]
# All filters share one grid, so one width/height ratio fits every image.
_shape = np.load(JWST_FILTERS[DEFAULT_FILTER]["img"], mmap_mode="r").shape
IMAGE_ASPECT = _shape[1] / _shape[0]

# Sky axes in RA/Dec. The demo grid is a north-up TAN projection, so RA and
# Dec can be drawn as straight axes: accurate to <0.2" at the Smith+2025
# sources and ~1.5" at the grid corners (one grid pixel is 0.3"). Markers are
# placed with the same mapping (pix_to_sky), so they line up exactly with the
# image; hover tooltips still show each source's catalogue RA/Dec. Image
# columns are flipped so RA increases with column, and the x axis is then
# inverted so east stays on the left.
_grid_wcs = pd.read_pickle(JWST_FILTERS[DEFAULT_FILTER]["wcs"])
_ny, _nx = _shape
_RA_EAST = float(_grid_wcs.pixel_to_world_values(-0.5, (_ny - 1) / 2)[0])
_RA_WEST = float(_grid_wcs.pixel_to_world_values(_nx - 0.5, (_ny - 1) / 2)[0])
_DEC_S = float(_grid_wcs.pixel_to_world_values((_nx - 1) / 2, -0.5)[1])
_DEC_N = float(_grid_wcs.pixel_to_world_values((_nx - 1) / 2, _ny - 0.5)[1])
SKY_BOUNDS = (_RA_WEST, _DEC_S, _RA_EAST, _DEC_N)
# Labels sit 8 image pixels above their marker. HoloViews label offsets are
# in axis (degree) units, so convert the pixel offset to Dec degrees.
LABEL_YOFFSET = 8 * (_DEC_N - _DEC_S) / _shape[0]


def pix_to_sky(x, y):
    """Image pixel (x, y) -> (RA, Dec) on the straight sky axes."""
    ra = _RA_EAST + (np.asarray(x) + 0.5) / _nx * (_RA_WEST - _RA_EAST)
    dec = _DEC_S + (np.asarray(y) + 0.5) / _ny * (_DEC_N - _DEC_S)
    return ra, dec


def _read_only(arr):
    arr.setflags(write=False)
    return arr


def _has_values(v):
    """True when a catalogue cell holds a non-empty array (not None / NaN)."""
    if v is None:
        return False
    if np.isscalar(v):
        return not pd.isna(v)
    return np.size(v) > 0


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def get_wcs(filter_name=DEFAULT_FILTER):
    return pd.read_pickle(JWST_FILTERS[filter_name]["wcs"])


@lru_cache(maxsize=None)
def get_img_data(filter_name=DEFAULT_FILTER):
    # mmap_mode='r' reads the file lazily; the OS shares its pages between
    # sessions, and it is already read-only.
    return np.load(JWST_FILTERS[filter_name]["img"], mmap_mode='r')


@lru_cache(maxsize=None)
def sky_array(filter_name=DEFAULT_FILTER):
    """The filter's image as float32, columns flipped for the RA axis.

    The files are float16, which the plotting needs as float32 (~12.5 MB per
    filter). Converting once here instead of once per visitor and view.
    """
    img = np.fliplr(np.asarray(get_img_data(filter_name), dtype=np.float32))
    return _read_only(np.ascontiguousarray(img))


@lru_cache(maxsize=None)
def rgb_channel(filter_name, low_pct=0.5, high_pct=99.5):
    """Percentile-clip + asinh stretch of one filter -> values in [0, 1]."""
    arr = np.asarray(get_img_data(filter_name), dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return _read_only(np.zeros_like(arr, dtype=np.float32))
    lo, hi = np.percentile(finite, [low_pct, high_pct])
    denom = max(hi - lo, 1e-12)
    scaled = np.clip((arr - lo) / denom, 0.0, 1.0)
    return _read_only((np.arcsinh(scaled * 10.0) / np.arcsinh(10.0)).astype(np.float32))


@lru_cache(maxsize=1)
def h2_column_density():
    """Herschel N(H2) on the sky axes: (array, bounds), or None if the file
    is missing. The array is oriented like sky_array() (row 0 = north, RA
    increasing with column) and bounds are (ra_min, dec_min, ra_max, dec_max)."""
    if not H2_MAP_PATH.exists():
        return None
    with np.load(H2_MAP_PATH, allow_pickle=False) as f:
        nh2 = _read_only(np.ascontiguousarray(f['nh2']))
        bounds = tuple(float(b) for b in f['bounds'])
    return nh2, bounds


# ---------------------------------------------------------------------------
# Smith+2025 catalogue
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_cat():
    return pd.read_pickle(CATALOGUE_PATH)


@lru_cache(maxsize=None)
def smith_catalogue(filter_name=DEFAULT_FILTER):
    """Smith+2025 catalogue with pixel and sky-axis positions on the grid."""
    cat = get_cat().copy()
    x, y = get_wcs(filter_name).world_to_pixel_values(
        cat['H2O_RA'].values, cat['H2O_Dec'].values)
    cat['x_pix'], cat['y_pix'] = x, y
    cat['ra_ax'], cat['dec_ax'] = pix_to_sky(cat['x_pix'], cat['y_pix'])
    cat['ID'] = cat.index
    cat.reset_index(drop=True, inplace=True)
    for col in ['H2O_N', 'H2O_N_err_lower', 'H2O_N_err_upper',
                'CO2_N', 'CO2_N_err_lower', 'CO2_N_err_upper',
                'CO_N',  'CO_N_err_lower',  'CO_N_err_upper',
                'H2_N']:
        cat[f'sci_{col}'] = cat[col].apply(lambda x: f"{x:.3e}")
    # Sources whose H2O band is only partially covered: N(H2O) comes from
    # a template fit, which both spectrum panels show instead of the
    # measured H2O baseline (see SHOW_H2O_TEMPLATE in the app).
    cat['H2O_partial'] = cat['Partial_H2O_OD_spec'].apply(_has_values)
    return cat


@lru_cache(maxsize=None)
def ice_map_region(filter_name, margin=40):
    """(x0, y0, x1, y1) in image pixels: the box around every Smith+2025
    source plus a margin, clipped to the image."""
    cat = smith_catalogue(filter_name)
    h, w = get_img_data(filter_name).shape
    x0 = max(int(np.floor(cat['x_pix'].min())) - margin, 0)
    y0 = max(int(np.floor(cat['y_pix'].min())) - margin, 0)
    x1 = min(int(np.ceil(cat['x_pix'].max())) + margin, w)
    y1 = min(int(np.ceil(cat['y_pix'].max())) + margin, h)
    return x0, y0, x1, y1


def interpolate_ice_map(species, filter_name, rows=None):
    """Cubic interpolation of N(species) over ice_map_region.

    rows: positional indices of the sources to use, or None for all of them.
    The all-sources map is the same for everyone, so it is computed once.
    """
    if rows is None:
        return _full_ice_map(species, filter_name)
    return _interpolate(species, filter_name, smith_catalogue(filter_name).iloc[rows])


@lru_cache(maxsize=None)
def _full_ice_map(species, filter_name):
    return _read_only(_interpolate(species, filter_name, smith_catalogue(filter_name)))


def _interpolate(species, filter_name, cat):
    x0, y0, x1, y1 = ice_map_region(filter_name)
    grid_x, grid_y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    return griddata((cat['x_pix'].values, cat['y_pix'].values), cat[f'{species}_N'].values,
                    (grid_x, grid_y), method='cubic', fill_value=np.nan)


# ---------------------------------------------------------------------------
# IceAge source catalogue
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def iceage_catalogue():
    cat = pd.read_pickle(IA_CATALOGUE_PATH).reset_index(drop=True)
    cat['_idx'] = cat.index
    return cat


@lru_cache(maxsize=None)
def iceage_catalogue_with_pixels(filter_name):
    cat = iceage_catalogue().copy()
    x, y = get_wcs(filter_name).world_to_pixel_values(cat['RA'].values, cat['Dec'].values)
    cat['x_pix'], cat['y_pix'] = x, y
    cat['ra_ax'], cat['dec_ax'] = pix_to_sky(x, y)
    return cat

