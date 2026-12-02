import numpy as np
import pandas as pd
from astropy.wcs import WCS  # noqa: F401  (needed for unpickling WCS objects)
from scipy.interpolate import griddata
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module='astropy')

from functools import lru_cache

import panel as pn
pn.extension("mathjax", "tabulator")
import io

import holoviews as hv
from holoviews.operation.datashader import regrid
hv.extension('bokeh')

import traceback
from collections import defaultdict

from bokeh.models import BasicTickFormatter, CustomJS
from bokeh.models.scales import LogScale

import param
from pathlib import Path

# ---------------------------------------------------------------------------
# Stream.trigger() normally aborts its whole subscriber loop if any one
# subscriber raises — and in a long-running server session, a single stale
# Plot.refresh callback (e.g. left behind by a dropped/reconnected session)
# is then enough to silently stop every *other* view (sky markers, CMD,
# ...) from ever updating again for the rest of the session, even
# though unrelated plain-function subscribers registered earlier still fire.
# This wraps the same logic with a per-subscriber try/except so one broken
# callback can't take down the rest of the app's cross-linked selection.
# ---------------------------------------------------------------------------
def _resilient_trigger(cls, streams, _defaultdict=defaultdict, _hv=hv, _traceback=traceback):
    items = [stream.contents.items() for stream in set(streams)]
    union = [kv for kvs in items for kv in kvs]

    subscriber_precedence = _defaultdict(list)
    for stream in streams:
        stream._on_trigger()
        for precedence, subscriber in stream._subscribers:
            subscriber_precedence[precedence].append(subscriber)
    sorted_subscribers = sorted(subscriber_precedence.items(), key=lambda x: x[0])
    subscribers = _hv.core.util.unique_iterator(
        [s for _, subs in sorted_subscribers for s in subs])

    with _hv.streams.triggering_streams(streams):
        for subscriber in subscribers:
            try:
                subscriber(**dict(union))
            except Exception:
                _traceback.print_exc()

    for stream in streams:
        with _hv.core.util.disable_constant(stream):
            if stream.transient:
                stream.reset()


hv.streams.Stream.trigger = classmethod(_resilient_trigger)

# ---------------------------------------------------------------------------
# HoloViews caches each plot's Bokeh ColorMapper handle and only *updates*
# it on later renders (for performance) — but it never checks whether the
# cached handle is still the right ColorMapper subclass for the current
# `cnorm`. With this app's regrid'd/dynamic image, an earlier render can
# leave a stale LinearColorMapper cached while the current frame wants an
# EqHistColorMapper (the default stretch here), and HoloViews then tries to
# read an EqHistColorMapper-only property off the stale LinearColorMapper,
# raising AttributeError and aborting that refresh (and, with it, every
# other update queued in the same Bokeh document tick). Discarding a
# type-mismatched cached handle before HoloViews touches it forces it down
# the "create fresh" branch instead of the "update in place" one that
# assumes the type never changes.
from holoviews.plotting.bokeh.element import ColorbarPlot
from bokeh.models import LinearColorMapper, LogColorMapper, EqHistColorMapper

# Bound as default-argument values (evaluated once, at def time) rather than
# looked up from module globals at call time — this script gets re-executed
# per Bokeh session, and a plot's deferred/async refresh callback can still
# be pending from a previous execution's namespace when it finally fires,
# so anything the patch needs must live on the function object itself.
def _patched_get_colormapper(self, eldim, element, ranges, style, factors=None,
                             colors=None, group=None, name='color_mapper',
                             _orig=ColorbarPlot._get_colormapper,
                             _linear=LinearColorMapper, _log=LogColorMapper,
                             _eqhist=EqHistColorMapper):
    cnorm_to_cls = {'linear': _linear, 'log': _log, 'eq_hist': _eqhist}
    cached = self.handles.get(name)
    expected_cls = cnorm_to_cls.get(self.cnorm)
    if cached is not None and expected_cls is not None and not isinstance(cached, expected_cls):
        del self.handles[name]
    return _orig(self, eldim, element, ranges, style, factors=factors,
                 colors=colors, group=group, name=name)


ColorbarPlot._get_colormapper = _patched_get_colormapper


# Single source of truth for the in-plot font stack. Mirrors the CSS stack
# used for Panel widgets so the page is visually unified.
OPTIMA_FONT = "Optima, 'URW Classico', Candara, 'Trebuchet MS', sans-serif"

def _polish_plot(plot, element):
    """Apply Optima font + tidy tick-number formatting to titles, axes,
    colour bars and legends. Skips formatter override on log scales so
    `10^18`-style ticks stay intact."""
    p = plot.handles.get('plot')
    if p is None:
        return
    fmt = BasicTickFormatter(
        precision=2, use_scientific=True,
        power_limit_high=4, power_limit_low=-3,
    )
    if p.title:
        p.title.text_font = OPTIMA_FONT
    for ax_list, scale in ((p.xaxis, p.x_scale), (p.yaxis, p.y_scale)):
        for ax in ax_list:
            ax.axis_label_text_font = OPTIMA_FONT
            ax.major_label_text_font = OPTIMA_FONT
            if not isinstance(scale, LogScale):
                ax.formatter = fmt
    # Colour bars + any other side-renderer that exposes font/formatter props
    for area in (p.right, p.above, p.below, p.left):
        for r in area:
            if hasattr(r, 'major_label_text_font'):
                r.major_label_text_font = OPTIMA_FONT
            if hasattr(r, 'title_text_font'):
                r.title_text_font = OPTIMA_FONT
            cb_fmt = getattr(r, 'formatter', None)
            # Tighten only the default linear formatter; leave log formatters alone
            if cb_fmt is not None and cb_fmt.__class__.__name__ == 'BasicTickFormatter':
                cb_fmt.precision = 2
                cb_fmt.use_scientific = True
                cb_fmt.power_limit_high = 4
                cb_fmt.power_limit_low = -3
    if hasattr(p, 'legend') and p.legend:
        for leg in p.legend:
            if hasattr(leg, 'label_text_font'):
                leg.label_text_font = OPTIMA_FONT

# Register the hook against every element type used in the app. HoloViews
# evaluates the hook at render time, so it picks up axes/colour bars on the
# bokeh figure regardless of which element triggered the draw.
hv.opts.defaults(
    hv.opts.Image(hooks=[_polish_plot]),
    hv.opts.Points(hooks=[_polish_plot]),
    hv.opts.Curve(hooks=[_polish_plot]),
    hv.opts.Labels(hooks=[_polish_plot]),
    hv.opts.RGB(hooks=[_polish_plot]),
    hv.opts.Area(hooks=[_polish_plot]),
)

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
LOGO_PATH = Path(__file__).resolve().parent / "assets" / "iceage_logo.png"
CATALOGUE_PATH = DATA_DIR / "Smith2025_Data_public.pkl"
IA_CATALOGUE_PATH = DATA_DIR / "IA_science_catalogue_public.pkl"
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
RA_DIM = hv.Dimension('ra_ax', label='RA (deg)')
DEC_DIM = hv.Dimension('dec_ax', label='Dec (deg)')


def keep_full_field_reset(plot, element):
    """HoloViews hook: make the Reset tool always return to the full field.

    The sky image is framewise, so every redraw (selecting a source,
    toggling labels) moves the ranges' reset target to the current zoom.
    A browser-side guard puts the reset target straight back, so Reset
    zooms out to the full field and the image is re-gridded for it.
    RA runs right-to-left, so the x range starts at the larger RA.
    """
    fig = plot.state
    if 'imi_full_reset' in fig.tags:
        return
    fig.tags = list(fig.tags) + ['imi_full_reset']
    ra_lo, dec_lo, ra_hi, dec_hi = SKY_BOUNDS
    for rng, lo, hi in ((fig.x_range, ra_hi, ra_lo), (fig.y_range, dec_lo, dec_hi)):
        rng.reset_start, rng.reset_end = lo, hi
        guard = CustomJS(args=dict(lo=lo, hi=hi), code=(
            "if (cb_obj.reset_start !== lo || cb_obj.reset_end !== hi)"
            " cb_obj.setv({reset_start: lo, reset_end: hi});"))
        rng.js_on_change('reset_start', guard)
        rng.js_on_change('reset_end', guard)



def pix_to_sky(x, y):
    """Image pixel (x, y) -> (RA, Dec) on the straight sky axes."""
    ra = _RA_EAST + (np.asarray(x) + 0.5) / _nx * (_RA_WEST - _RA_EAST)
    dec = _DEC_S + (np.asarray(y) + 0.5) / _ny * (_DEC_N - _DEC_S)
    return ra, dec


def sky_image(img):
    """hv.Image of a grid image on RA/Dec axes (use with invert_xaxis=True)."""
    return hv.Image(np.fliplr(np.asarray(img, dtype=np.float32)),
                    bounds=SKY_BOUNDS, kdims=[RA_DIM, DEC_DIM])


# Data export (filename box + Download button) is switched off for now. The
# code is kept in both views; set this to True to bring it back.
ENABLE_EXPORT = False

# Partial-H2O sources: plot the H2O template fitted to the covered part of the
# band (the template gives their N(H2O)) with its baseline in the flux panel and
# the measured partial optical depth in the OD panel. False = plot none of these.
SHOW_H2O_TEMPLATE = True

# Source-marker colour shared by both sky views (catalogue markers add
# transparency; the Smith+2025 stars are drawn opaque).
MARKER_BLUE = '#2171b5'

# Sky-view layout: the image fills the left column; the two spectrum plots
# (SPECTRUM_HEIGHT px each) sit above the column-density table on the right.
SPECTRUM_HEIGHT = 225
TABLE_HEIGHT = 280

IMAGE_DISCLAIMER = (
    "the images shown are for demonstration purposes only. Each is a downsampled, "
    "quick-look combination of the IceAge (JWST GO 1309) per-observation mosaics for "
    "that filter. All measurements (spectra, column densities, photometry) come from "
    "the per-observation data reduced with the JWST pipeline, not from these images."
)

STRETCH_OPTIONS = ["eq_hist", "log", "linear"]
CMAP_OPTIONS = [
    "gist_heat", "viridis", "gray", "inferno",
    "magma", "plasma", "cividis", "gnuplot2",
]


@lru_cache(maxsize=8)
def get_wcs(filter_name=DEFAULT_FILTER):
    return pd.read_pickle(JWST_FILTERS[filter_name]["wcs"])


@lru_cache(maxsize=8)
def get_img_data(filter_name=DEFAULT_FILTER):
    # mmap_mode='r' avoids loading the full array into RAM up front; rasterize
    # / regrid only materialise the slices they need.
    return np.load(JWST_FILTERS[filter_name]["img"], mmap_mode='r')


@lru_cache(maxsize=1)
def get_cat():
    return pd.read_pickle(CATALOGUE_PATH)


class EscClearer(pn.reactive.ReactiveHTML):
    """Invisible widget that counts Esc key presses (`pressed`), so a view
    can clear its selection on Esc. Defined once at module level: the
    browser must know this widget type when the page first loads, so a view
    built later (the catalogue view) can't define its own. Every instance
    registers a handler; one window listener calls them all."""
    pressed = param.Integer(default=0)
    _template = '<div style="display:none"></div>'
    _scripts = {
        'render': """
            window.__imi_esc_handlers = window.__imi_esc_handlers || [];
            window.__imi_esc_handlers.push(function () { data.pressed = data.pressed + 1; });
            if (!window.__imi_esc_bound) {
                window.__imi_esc_bound = true;
                window.addEventListener('keydown', function (e) {
                    if (e.key === 'Escape') {
                        window.__imi_esc_handlers.forEach(function (h) {
                            try { h(); } catch (err) {}
                        });
                    }
                });
            }
        """,
    }


from bokeh.models.widgets.tables import HTMLTemplateFormatter, NumberFormatter

# Table cells showing a value with its errors stacked beside it, e.g.
# 4.82 with +1.04 above -0.67. Drawn in the browser from numeric columns
# (value + error columns, which the table hides), so sorting stays numeric.
_JS_NUMBER = {
    'fixed2': 'Number({v}).toFixed(2)',          # 2 decimal places
    'sig3': 'Number({v}).toPrecision(3)',        # 3 significant figures
    'sig2': 'Number({v}).toPrecision(2)',
}


def value_with_errors_template(hi_field, lo_field, fmt, err_fmt=None, partial_field=None):
    """HTMLTemplateFormatter template: value with +hi / -lo stacked beside it.
    Missing values show as a dash; rows with `partial_field` true are coloured
    and marked with a dagger."""
    err_fmt = err_fmt or fmt
    val = _JS_NUMBER[fmt].format(v='value')
    hi = _JS_NUMBER[err_fmt].format(v=hi_field)
    lo = _JS_NUMBER[err_fmt].format(v=lo_field)
    body = (f'<span class="imi-val"><%= {val} %></span>'
            f'<span class="imi-err"><sup>+<%= {hi} %></sup><sub>−<%= {lo} %></sub></span>')
    if partial_field:
        body = (f'<span class="<%= {partial_field} ? \'imi-partial\' : \'\' %>">{body}'
                f'<%= {partial_field} ? \'†\' : \'\' %></span>')
    return ('<% if (value === null || value === undefined || isNaN(value)) { %>–'
            f'<% }} else {{ %>{body}<% }} %>')


def value_with_errors_css(value_px, err_px):
    return (f":host .imi-val {{ font-size: {value_px}px; vertical-align: middle; }}"
            ":host .imi-err { display: inline-flex; flex-direction: column;"
            " align-items: flex-start; vertical-align: middle; margin-left: 1px;"
            f" font-size: {err_px}px; line-height: 1.0; }}"
            ":host .imi-partial { color: #c25e00; font-weight: 600; }"
            ":host .imi-err sup, :host .imi-err sub { vertical-align: baseline;"
            " font-size: inherit; }")


def _has_values(v):
    """True when a catalogue cell holds a non-empty array (not None / NaN)."""
    if v is None:
        return False
    if np.isscalar(v):
        return not pd.isna(v)
    return np.size(v) > 0


def make_smith2025_view():
    """Smith+2025 view: sky image, spectra, column-density table, ice maps,
    correlation plots and RGB builder. Returns a Panel Column."""
    @lru_cache(maxsize=8)
    def get_pixels(filter_name=DEFAULT_FILTER):
        cat = get_cat()
        wcs = get_wcs(filter_name)
        return wcs.world_to_pixel_values(cat['H2O_RA'].values, cat['H2O_Dec'].values)

    @lru_cache(maxsize=8)
    def get_cat_with_pixels(filter_name=DEFAULT_FILTER):
        cat = get_cat().copy()
        pixels = get_pixels(filter_name)
        cat['x_pix'], cat['y_pix'] = pixels[0], pixels[1]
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
        # measured H2O baseline (see SHOW_H2O_TEMPLATE).
        cat['H2O_partial'] = cat['Partial_H2O_OD_spec'].apply(_has_values)
        return cat

    # ------------------------------------------------------------------
    # Streams: selection state, label toggle, image-display state, ice-map
    # "live" toggles. Plot functions subscribe to whichever streams they need.
    # ------------------------------------------------------------------
    class SelectedIndices(hv.streams.Stream):
        selected_indices = hv.param.List(default=[], doc="Selected object indices")
    selected_indices = SelectedIndices(selected_indices=[], transient=False)

    class ImageDisplay(hv.streams.Stream):
        filter_name = hv.param.String(default=DEFAULT_FILTER)
        stretch = hv.param.String(default="eq_hist")
        cmap = hv.param.String(default="gist_heat")
    image_display = ImageDisplay()

    class ShowLabels(hv.streams.Stream):
        show_labels = hv.param.Boolean(default=True)
    show_labels_stream = ShowLabels()

    class IceMapLive(hv.streams.Stream):
        h2o_live = hv.param.Boolean(default=False)
        co2_live = hv.param.Boolean(default=False)
        co_live = hv.param.Boolean(default=False)
    ice_live = IceMapLive()

    def update_selected_indices(index=[], index_CO2=[], index_CO=[], index_H2O=[],
                                index_H2O_CO2=[], index_H2O_CO=[], index_CO2_CO=[],
                                index_table=[]):
        combined = list(set(index + index_CO2 + index_CO + index_H2O +
                            index_H2O_CO2 + index_H2O_CO + index_CO2_CO + index_table))
        selected_indices.event(selected_indices=combined)

    esc_clearer = EscClearer()

    # ------------------------------------------------------------------
    # Sky image + source overlay
    # ------------------------------------------------------------------
    # Image pipeline. Built in three layers so that rasterize is applied at the
    # OUTER level (avoiding the nested-DynamicMap bug) while cnorm/cmap/title
    # remain reactive to the image_display stream:
    #   1. plot_image_raw -> hv.Image of the chosen filter
    #   2. rasterize(...) -> downsamples for fast pan/zoom
    #   3. .apply(style_image, streams=...) -> reapplies cnorm/cmap/title
    #      whenever stretch/cmap/filter_name change
    def plot_image_raw(filter_name=DEFAULT_FILTER, *args, **kwargs):
        return sky_image(get_img_data(filter_name))

    def style_image(plot, stretch="eq_hist", cmap="gist_heat",
                    filter_name=DEFAULT_FILTER, *args, **kwargs):
        return plot.opts(
            cnorm=stretch, cmap=cmap, colorbar=True,
            # Fill the column width; height follows from the image shape so
            # the sky is not stretched. RA increases to the left (east).
            responsive=True, aspect=IMAGE_ASPECT, invert_xaxis=True,
            title=f"JWST {filter_name}",
            framewise=True, bgcolor='white', hooks=[keep_full_field_reset],
        )

    def plot_source_locations(selected_indices, filter_name=DEFAULT_FILTER, *args, **kwargs):
        cat = get_cat_with_pixels(filter_name)
        return hv.Points(
            cat,
            kdims=[RA_DIM, DEC_DIM],
            vdims=['ID', 'H2O_RA', 'H2O_Dec',
                   'sci_H2O_N', 'H2O_N_err_lower', 'H2O_N_err_upper',
                   'sci_CO2_N', 'CO2_N_err_lower', 'CO2_N_err_upper',
                   'sci_CO_N', 'CO_N_err_lower', 'CO_N_err_upper',
                   'sci_H2_N'],
        ).opts(
            marker='star', size=11,
            line_color=MARKER_BLUE, line_width=1.5, fill_alpha=0, alpha=1.0,
            tools=['tap', 'lasso_select', 'hover'],
            hover_tooltips=[('ID', '@ID'),
                            ('RA', '@H2O_RA'),
                            ('Dec', '@H2O_Dec'),
                            ('N H₂O', '@sci_H2O_N'),
                            ('N CO₂', '@sci_CO2_N'),
                            ('N CO', '@sci_CO_N'),
                            ('N H₂', '@sci_H2_N')],
            selected=selected_indices,
            selection_line_color='#1f9d55',
            selection_line_width=2.5,
            selection_fill_alpha=0,
            selection_alpha=1,
            nonselection_line_color=MARKER_BLUE,
            nonselection_alpha=0.45,
        )

    def plot_labels(selected_indices=[], show_labels=True, filter_name=DEFAULT_FILTER, *args, **kwargs):
        # When labels are on, show every source's ID — selecting a source must
        # NOT hide other labels. Selected sources get an extra green overlay so
        # they stand out without removing any context.
        #
        # IMPORTANT: this DynamicMap callback must return a TYPE-STABLE result
        # between renders. Returning a single Labels in one frame and an
        # Overlay in the next breaks HoloViews' incremental update and causes
        # the whole sky overlay (image + points + labels) to vanish on
        # selection. So we ALWAYS return the same `Overlay(base, sel)` shape,
        # leaving whichever layer isn't needed empty.
        cat = get_cat_with_pixels(filter_name)
        empty = cat.iloc[0:0]
        base_data = cat if show_labels else empty
        sel_data = cat.iloc[selected_indices] if (show_labels and selected_indices) else empty
        base = hv.Labels(base_data, kdims=[RA_DIM, DEC_DIM], vdims=['ID']).opts(
            text_color=MARKER_BLUE, text_font_size='10pt', yoffset=LABEL_YOFFSET)
        sel = hv.Labels(sel_data, kdims=[RA_DIM, DEC_DIM], vdims=['ID']).opts(
            text_color='#1f9d55', text_font_size='12pt',
            text_font_style='bold', yoffset=LABEL_YOFFSET)
        return base * sel

    img_inner_dmap = hv.DynamicMap(plot_image_raw, streams=[image_display])
    # regrid is purpose-built for raster images and is noticeably faster than
    # rasterize for this case (datashader bilinear regridding rather than
    # general aggregation). precompute=True caches the regridding mesh.
    img_dmap = regrid(img_inner_dmap, precompute=True).apply(
        style_image, streams=[image_display],
    )
    points = hv.DynamicMap(plot_source_locations, streams=[selected_indices, image_display])
    labels = hv.DynamicMap(plot_labels, streams=[selected_indices, show_labels_stream, image_display])
    points_stream = hv.streams.Selection1D(source=points)
    points_stream.add_subscriber(update_selected_indices)

    sky_view = (img_dmap * points * labels)

    # ------------------------------------------------------------------
    # Ice column density maps (interpolated). The "live" toggle decides
    # whether the map respects the current source selection or always
    # interpolates over the full catalogue.
    # ------------------------------------------------------------------
    @lru_cache(maxsize=8)
    def ice_map_region(filter_name, margin=40):
        """(x0, y0, x1, y1) in image pixels: the box around every catalogue
        source plus a margin, clipped to the image."""
        cat = get_cat_with_pixels(filter_name)
        h, w = get_img_data(filter_name).shape
        x0 = max(int(np.floor(cat['x_pix'].min())) - margin, 0)
        y0 = max(int(np.floor(cat['y_pix'].min())) - margin, 0)
        x1 = min(int(np.ceil(cat['x_pix'].max())) + margin, w)
        y1 = min(int(np.ceil(cat['y_pix'].max())) + margin, h)
        return x0, y0, x1, y1

    def _ice_map(species, cmap_name, title, selected_indices, live, filter_name):
        cat = get_cat_with_pixels(filter_name)
        img_data = get_img_data(filter_name)
        if live and selected_indices and len(selected_indices) > 0:
            cat_sel = cat.iloc[selected_indices]
        else:
            cat_sel = cat
        x = cat_sel['x_pix'].values
        y = cat_sel['y_pix'].values
        vals = cat_sel[f'{species}_N'].values
        # Interpolate only over the region around the full catalogue (fixed,
        # so the maps don't jump when the selection changes), not the whole
        # image grid, which is mostly empty here.
        x0, y0, x1, y1 = ice_map_region(filter_name)
        grid_x, grid_y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        grid = griddata((x, y), vals, (grid_x, grid_y), method='cubic', fill_value=np.nan)
        # RA/Dec axes like the sky view, but with their own axis names
        # ('map_ra', 'map_dec') so they are not linked to the sky image's
        # axes (which would show the full image range).
        map_ra = hv.Dimension('map_ra', label='RA (deg)')
        map_dec = hv.Dimension('map_dec', label='Dec (deg)')
        ra_w, dec_s = pix_to_sky(x1, y0)
        ra_e, dec_n = pix_to_sky(x0, y1)
        im = hv.Image(np.fliplr(np.flipud(grid)),
                      bounds=(float(ra_w), float(dec_s), float(ra_e), float(dec_n)),
                      kdims=[map_ra, map_dec]).opts(
            cmap=cmap_name, colorbar=True, logz=True, title=title,
            responsive=True, aspect=(x1 - x0) / (y1 - y0), invert_xaxis=True,
        )
        species_label = {'H2O': 'H₂O', 'CO2': 'CO₂', 'CO': 'CO'}[species]
        scatter = hv.Points(cat_sel.rename(columns={'ra_ax': 'map_ra', 'dec_ax': 'map_dec'}),
                            kdims=[map_ra, map_dec],
                            vdims=['ID', f'sci_{species}_N']).opts(
            marker='star', size=11, color='black', fill_alpha=0, alpha=0.8,
            tools=['hover'],
            hover_tooltips=[('ID', '@ID'), (f'N {species_label}', f'@sci_{species}_N')],
        )
        return im * scatter

    def plot_h2o_n_map(selected_indices, h2o_live=True, co2_live=True, co_live=True,
                       filter_name=DEFAULT_FILTER, *args, **kwargs):
        return _ice_map('H2O', 'Blues', 'Interpolated H₂O Column Density Map',
                        selected_indices, h2o_live, filter_name)

    def plot_co2_n_map(selected_indices, h2o_live=True, co2_live=True, co_live=True,
                       filter_name=DEFAULT_FILTER, *args, **kwargs):
        return _ice_map('CO2', 'Purples', 'Interpolated CO₂ Column Density Map',
                        selected_indices, co2_live, filter_name)

    def plot_co_n_map(selected_indices, h2o_live=True, co2_live=True, co_live=True,
                      filter_name=DEFAULT_FILTER, *args, **kwargs):
        return _ice_map('CO', 'Greens', 'Interpolated CO Column Density Map',
                        selected_indices, co_live, filter_name)

    h2o_n_map = hv.DynamicMap(plot_h2o_n_map, streams=[selected_indices, ice_live, image_display])
    co2_n_map = hv.DynamicMap(plot_co2_n_map, streams=[selected_indices, ice_live, image_display])
    co_n_map  = hv.DynamicMap(plot_co_n_map,  streams=[selected_indices, ice_live, image_display])

    # ------------------------------------------------------------------
    # Correlation scatter plots
    # ------------------------------------------------------------------
    def _scatter(cat, selected_indices, x_kdim, y_kdim, vdims, color, xlabel, ylabel, title, hover_tooltips):
        indices = selected_indices if selected_indices and len(selected_indices) > 0 else []
        return hv.Points(cat, kdims=[x_kdim, y_kdim], vdims=vdims).opts(
            responsive=True, aspect=1,
            color=color, size=6, marker='circle',
            alpha=0.7 if indices else 0.4,
            tools=['hover', 'tap', 'lasso_select'],
            xlabel=xlabel, ylabel=ylabel, title=title,
            hover_tooltips=hover_tooltips,
            selected=indices,
            nonselection_alpha=0.1 if indices else 0.4,
        )

    def plot_h2_vs_h2o(selected_indices, *args, **kwargs):
        cat = get_cat_with_pixels(image_display.filter_name)
        return _scatter(cat, selected_indices, 'H2_N', 'H2O_N',
                        ['ID', 'sci_H2_N', 'sci_H2O_N'], 'blue',
                        'N H₂', 'N H₂O', 'N H₂ vs. N H₂O',
                        [('ID', '@ID'), ('N H₂O', '@sci_H2O_N'), ('N H₂', '@sci_H2_N')])

    def plot_h2_vs_co2(selected_indices, *args, **kwargs):
        cat = get_cat_with_pixels(image_display.filter_name)
        return _scatter(cat, selected_indices, 'H2_N', 'CO2_N',
                        ['ID', 'sci_H2_N', 'sci_CO2_N'], 'purple',
                        'N H₂', 'N CO₂', 'N H₂ vs. N CO₂',
                        [('ID', '@ID'), ('N H₂', '@sci_H2_N'), ('N CO₂', '@sci_CO2_N')])

    def plot_h2_vs_co(selected_indices, *args, **kwargs):
        cat = get_cat_with_pixels(image_display.filter_name)
        return _scatter(cat, selected_indices, 'H2_N', 'CO_N',
                        ['ID', 'sci_H2_N', 'sci_CO_N'], 'green',
                        'N H₂', 'N CO', 'N H₂ vs. N CO',
                        [('ID', '@ID'), ('N H₂', '@sci_H2_N'), ('N CO', '@sci_CO_N')])

    def plot_h2o_vs_co2(selected_indices, *args, **kwargs):
        cat = get_cat_with_pixels(image_display.filter_name)
        return _scatter(cat, selected_indices, 'H2O_N', 'CO2_N',
                        ['ID', 'sci_H2O_N', 'sci_CO2_N'], 'k',
                        'N H₂O', 'N CO₂', 'N H₂O vs. N CO₂',
                        [('ID', '@ID'), ('N H₂O', '@sci_H2O_N'), ('N CO₂', '@sci_CO2_N')])

    def plot_h2o_vs_co(selected_indices, *args, **kwargs):
        cat = get_cat_with_pixels(image_display.filter_name)
        return _scatter(cat, selected_indices, 'H2O_N', 'CO_N',
                        ['ID', 'sci_H2O_N', 'sci_CO_N'], 'k',
                        'N H₂O', 'N CO', 'N H₂O vs. N CO',
                        [('ID', '@ID'), ('N H₂O', '@sci_H2O_N'), ('N CO', '@sci_CO_N')])

    def plot_co_vs_co2(selected_indices, *args, **kwargs):
        cat = get_cat_with_pixels(image_display.filter_name)
        return _scatter(cat, selected_indices, 'CO_N', 'CO2_N',
                        ['ID', 'sci_CO_N', 'sci_CO2_N'], 'k',
                        'N CO', 'N CO₂', 'N CO vs. N CO₂',
                        [('ID', '@ID'), ('N CO₂', '@sci_CO2_N'), ('N CO', '@sci_CO_N')])

    scatter_H2O     = hv.DynamicMap(plot_h2_vs_h2o,  streams=[selected_indices, image_display])
    scatter_CO2     = hv.DynamicMap(plot_h2_vs_co2,  streams=[selected_indices, image_display])
    scatter_CO      = hv.DynamicMap(plot_h2_vs_co,   streams=[selected_indices, image_display])
    scatter_H2O_CO2 = hv.DynamicMap(plot_h2o_vs_co2, streams=[selected_indices, image_display])
    scatter_H2O_CO  = hv.DynamicMap(plot_h2o_vs_co,  streams=[selected_indices, image_display])
    scatter_CO2_CO  = hv.DynamicMap(plot_co_vs_co2,  streams=[selected_indices, image_display])

    for scatter, name in zip(
        [scatter_H2O, scatter_CO2, scatter_CO, scatter_H2O_CO2, scatter_H2O_CO, scatter_CO2_CO],
        ['index_H2O', 'index_CO2', 'index_CO', 'index_H2O_CO2', 'index_H2O_CO', 'index_CO2_CO']
    ):
        stream = hv.streams.Selection1D(source=scatter).rename(index=name)
        stream.add_subscriber(update_selected_indices)

    # ------------------------------------------------------------------
    # Spectrum and optical-depth spectrum panels
    # ------------------------------------------------------------------
    def plot_spectrum(selected_indices, *args, **kwargs):
        cat = get_cat_with_pixels(image_display.filter_name)
        indices = selected_indices if selected_indices and len(selected_indices) > 0 else []
        overlays = []
        color_cycle = ['black', 'red', 'green', 'orange', 'purple', 'brown', 'magenta', 'cyan']
        if indices:
            for num, i in enumerate(indices):
                row = cat.iloc[i]
                title = (f"Spectrum ID: {row['ID']}" if len(indices) == 1
                         else f"Spectrum IDs {', '.join(str(cat.iloc[j]['ID']) for j in indices)}")
                color = 'black' if num == 0 else color_cycle[num % len(color_cycle)]
                h2o_wls = np.array(row['H2O_WLs']);  h2o_fluxes = np.array(row['H2O_Fluxes']);  h2o_baseline = np.array(row['H2O_Baseline'])
                co2_wls = np.array(row['CO2_WLs']);  co2_fluxes = np.array(row['CO2_Fluxes']);  co2_baseline = np.array(row['CO2_Baseline'])
                co_wls  = np.array(row['CO_WLs']);   co_fluxes  = np.array(row['CO_Fluxes']);   co_baseline  = np.array(row['CO_Baseline'])
                curve = hv.Curve((h2o_wls, h2o_fluxes), 'Wavelength (μm)', 'Flux (mJy)').opts(
                    xlim=(2.4, 5.1), ylim=(1e-3, 0.7), logy=True, line_width=0.75, color=color, title=title)
                if not row['H2O_partial']:
                    curve = curve * hv.Curve((h2o_wls, h2o_baseline)).opts(
                        color='blue', line_dash='dashed', alpha=0.7)
                elif SHOW_H2O_TEMPLATE:
                    # Partial-H2O sources: the template fitted to the covered
                    # part of the band (dashed, in the source's colour, as in
                    # the OD panel) and the baseline used with it.
                    t_wls = np.array(row['Fitted_to_Partial_Temp_H2O_WLs'], dtype=float)
                    curve = (curve
                             * hv.Curve((t_wls, np.array(row['Fitted_to_Partial_Temp_H2O_BL'], dtype=float))).opts(
                                 color='blue', line_dash='dashed', alpha=0.7)
                             * hv.Curve((t_wls, np.array(row['Fitted_to_Partial_Temp_H2O_spec'], dtype=float))).opts(
                                 color=color, line_dash='dashed', line_width=1.8))
                overlays.append(
                    curve
                    * hv.Curve((co2_wls, co2_fluxes), 'Wavelength (μm)', 'CO₂ Flux (mJy)').opts(color=color, line_width=0.75)
                    * hv.Curve((co2_wls, co2_baseline)).opts(color='purple', line_dash='dashed', alpha=0.7)
                    * hv.Curve((co_wls,  co_fluxes),  'Wavelength (μm)', 'CO Flux (mJy)').opts(color=color, line_width=0.75)
                    * hv.Curve((co_wls,  co_baseline)).opts(color='green',   line_dash='dashed', alpha=0.7)
                )
        else:
            overlays = [hv.Curve([], 'Wavelength (μm)', 'Flux').opts(title="No selection")]
        return hv.Overlay(overlays).opts(responsive=True, height=SPECTRUM_HEIGHT, active_tools=['pan'],
                                         xlim=(2.4, 5.1), ylim=(1e-3, 0.7), logy=True)

    def plot_od_spectrum(selected_indices, *args, **kwargs):
        cat = get_cat_with_pixels(image_display.filter_name)
        indices = selected_indices if selected_indices and len(selected_indices) > 0 else []
        overlays = []
        n_partial = 0
        color_cycle = ['black', 'red', 'green', 'orange', 'purple', 'brown', 'magenta', 'cyan']
        if indices:
            for num, i in enumerate(indices):
                row = cat.iloc[i]
                title = (f"OD Spectrum ID {row['ID']}" if len(indices) == 1
                         else f"OD Spectrum IDs {', '.join(str(cat.iloc[j]['ID']) for j in indices)}")
                color = 'black' if num == 0 else color_cycle[num % len(color_cycle)]
                h2o_wls = np.array(row['H2O_WLs']); h2o_od = np.array(row['H2O_OD_spec'])
                co2_wls = np.array(row['CO2_WLs']); co2_od = np.array(row['CO2_OD_spec'])
                co_wls  = np.array(row['CO_WLs']);  co_od  = np.array(row['CO_OD_spec'])
                # Partial-H2O sources: the H2O band is only partly covered, so
                # show the measured partial optical depth plus the template
                # fitted to it (dashed, in the same colour as the source's
                # spectrum); the template is what N(H2O) comes from.
                template = None
                if row['H2O_partial']:
                    h2o_wls = h2o_od = np.array([])
                    if SHOW_H2O_TEMPLATE:
                        h2o_wls = np.array(row['Partial_H2O_OD_spec_WL'], dtype=float)
                        h2o_od = np.array(row['Partial_H2O_OD_spec'], dtype=float)
                        t_wls = np.array(row['Fitted_to_Partial_Temp_H2O_WLs'], dtype=float)
                        t_od = np.array(row['Fitted_to_Partial_Temp_H2O_OD_spec'], dtype=float)
                        template = hv.Curve((t_wls, t_od), 'Wavelength (μm)', 'Optical Depth').opts(
                            color=color, line_dash='dashed', line_width=1.8)
                        n_partial += 1
                h2o_curve = hv.Curve((h2o_wls, h2o_od), 'Wavelength (μm)', 'Optical Depth').opts(
                    color=color, title=title, alpha=0.75, line_width=0.75)
                co2_curve = hv.Curve((co2_wls, co2_od), 'Wavelength (μm)', 'Optical Depth').opts(
                    color=color, alpha=0.75, line_width=0.75)
                co_curve  = hv.Curve((co_wls,  co_od),  'Wavelength (μm)', 'Optical Depth').opts(
                    color=color, alpha=0.75, line_width=0.75)
                # Shade the integrating regions for each ice (for partial-H2O
                # sources, under the template rather than the partial data).
                h2o_shade = (t_wls, t_od) if template is not None else (h2o_wls, h2o_od)
                for wls, od, lo, hi, fill_color in (
                    (*h2o_shade, 2.715, 3.35,  'lightblue'),
                    (co2_wls, co2_od, 4.2,   4.34,  'purple'),
                    (co_wls,  co_od,  4.65,  4.705, 'green'),
                ):
                    mask = (wls >= lo) & (wls <= hi) & (od > 0)
                    if np.any(mask):
                        area = hv.Area((wls[mask], od[mask])).opts(color=fill_color, alpha=0.4, line_alpha=0)
                        if fill_color == 'lightblue':
                            h2o_curve = h2o_curve * area
                        elif fill_color == 'purple':
                            co2_curve = co2_curve * area
                        else:
                            co_curve = co_curve * area
                layer = h2o_curve * co2_curve * co_curve
                if template is not None:
                    layer = layer * template
                overlays.append(layer)
            if n_partial:
                overlays.append(hv.Text(3.38, 4.55, '† dashed: H₂O template for N(H₂O)',
                                        halign='left', fontsize=9).opts(text_color='#333333'))
        else:
            overlays = [hv.Curve([], 'Wavelength (μm)', 'Optical Depth').opts(title="No selection")]
        return hv.Overlay(overlays).opts(responsive=True, height=SPECTRUM_HEIGHT, active_tools=['pan'],
                                         xlim=(2.4, 5.1), ylim=(-0.2, 5))

    spectrum_map    = hv.DynamicMap(plot_spectrum,    streams=[selected_indices])
    od_spectrum_map = hv.DynamicMap(plot_od_spectrum, streams=[selected_indices])

    # ------------------------------------------------------------------
    # Column-density table. One compact column per species: the value with
    # its asymmetric errors stacked as super/subscripts (VALUE_WITH_ERRORS),
    # all in a fixed unit given in the header, so every column fits without
    # sideways scrolling. The data stay numeric (errors in hidden columns),
    # so sorting by a column sorts by value.
    # Shows the selected sources, or every source when nothing is selected.
    # ------------------------------------------------------------------
    # (species, catalogue prefix, unit exponent): N is shown in 10^exp cm⁻².
    TABLE_SPECIES = [('H₂O', 'H2O', 18), ('CO₂', 'CO2', 18), ('CO', 'CO', 18)]
    H2_EXP = 22
    _SUP = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')

    def _header(label, exp):
        return f"N({label}) / 10{str(exp).translate(_SUP)}"

    def column_density_df(indices):
        cat = get_cat_with_pixels(image_display.filter_name)
        sub = cat.iloc[indices] if indices else cat
        data = {'ID': sub['ID'].values,
                'H2O_partial': sub['H2O_partial'].values.astype(bool)}
        for _, key, exp in TABLE_SPECIES:
            k = 10.0 ** exp
            data[key] = sub[f'{key}_N'].values / k
            data[f'{key}_lo'] = sub[f'{key}_N_err_lower'].values / k
            data[f'{key}_hi'] = sub[f'{key}_N_err_upper'].values / k
        data['H2'] = sub['H2_N'].values / 10.0 ** H2_EXP
        return pd.DataFrame(data)

    _hidden = ['H2O_partial'] + [f'{key}_{e}' for _, key, _ in TABLE_SPECIES for e in ('lo', 'hi')]
    _titles = {key: _header(label, exp) for label, key, exp in TABLE_SPECIES}
    _titles['H2'] = _header('H₂', H2_EXP)
    _formatters = {
        key: HTMLTemplateFormatter(template=value_with_errors_template(
            f'{key}_hi', f'{key}_lo', 'fixed2',
            partial_field='H2O_partial' if key == 'H2O' else None))
        for _, key, _ in TABLE_SPECIES}
    _formatters['H2'] = NumberFormatter(format='0.00')
    column_table = pn.widgets.Tabulator(
        column_density_df([]),
        show_index=False, disabled=True, selectable=False,
        layout='fit_columns',
        hidden_columns=_hidden, titles=_titles, formatters=_formatters,
        text_align={c: 'center' for c in ['ID', 'H2'] + [k for _, k, _ in TABLE_SPECIES]},
        widths={'ID': 60},
        height=TABLE_HEIGHT, sizing_mode='stretch_width',
        stylesheets=[":host .tabulator { font-size: 17px; }"
                     ":host .tabulator-col-title { font-size: 15px; }"
                     ":host .tabulator-cell { line-height: 1.1; padding: 5px 4px; }"
                     + value_with_errors_css(19, 13.5)],
    )
    column_table_title = pn.pane.Markdown(
        "**Column densities (cm⁻²)** — all sources", margin=(0, 5))
    column_table_note = pn.pane.Markdown(
        "<span style='color:#c25e00; font-weight:600'>†</span> "
        "H₂O band only partly covered: N(H₂O) from a template fit.",
        margin=(0, 5), styles={'font-size': '13px', 'color': '#5a6580'})

    def _refresh_table(selected_indices=None, **kwargs):
        idx = list(selected_indices or [])
        column_table.value = column_density_df(idx)
        column_table_title.object = (
            f"**Column densities (cm⁻²)** — {len(idx)} selected" if idx
            else "**Column densities (cm⁻²)** — all sources")
    selected_indices.add_subscriber(_refresh_table)

    # ------------------------------------------------------------------
    # RGB composite image builder. Three filter selects + a build button
    # produce an asinh-stretched colour composite. Stays out of the main
    # render loop (only computed on demand).
    # ------------------------------------------------------------------
    def _rgb_stretch(arr, low_pct=0.5, high_pct=99.5):
        """Percentile-clip + asinh stretch -> values in [0, 1]."""
        arr = np.asarray(arr, dtype=np.float32)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return np.zeros_like(arr, dtype=np.float32)
        lo, hi = np.percentile(finite, [low_pct, high_pct])
        denom = max(hi - lo, 1e-12)
        scaled = np.clip((arr - lo) / denom, 0.0, 1.0)
        return (np.arcsinh(scaled * 10.0) / np.arcsinh(10.0)).astype(np.float32)

    def make_rgb_image(r_filter, g_filter, b_filter):
        r_img = _rgb_stretch(get_img_data(r_filter))
        g_img = _rgb_stretch(get_img_data(g_filter))
        b_img = _rgb_stretch(get_img_data(b_filter))
        # All filters share the same downsampled grid (verified file sizes
        # match), so stacking is straightforward.
        rgb = np.fliplr(np.dstack([r_img, g_img, b_img]))
        return hv.RGB(rgb, bounds=SKY_BOUNDS, kdims=[RA_DIM, DEC_DIM]).opts(
            frame_width=720, aspect=IMAGE_ASPECT, invert_xaxis=True,
            title=f'RGB Composite — R:{r_filter}  G:{g_filter}  B:{b_filter}',
            bgcolor='white',
        )

    # ==================================================================
    # Widgets
    # ==================================================================

    # --- Image display: filter / stretch / colormap ---
    filter_select  = pn.widgets.Select(name='JWST Filter', options=AVAILABLE_FILTERS,
                                       value=DEFAULT_FILTER, width=140)
    stretch_select = pn.widgets.Select(name='Stretch', options=STRETCH_OPTIONS,
                                       value='eq_hist', width=120)
    cmap_select    = pn.widgets.Select(name='Colormap', options=CMAP_OPTIONS,
                                       value='gist_heat', width=140)

    def on_image_display_change(event):
        image_display.event(
            filter_name=filter_select.value,
            stretch=stretch_select.value,
            cmap=cmap_select.value,
        )
    filter_select.param.watch(on_image_display_change, 'value')
    stretch_select.param.watch(on_image_display_change, 'value')
    cmap_select.param.watch(on_image_display_change, 'value')

    # --- Label toggle ---
    label_toggle = pn.widgets.Toggle(name='Show/Hide ID Labels', value=True, button_type='primary', width=170)
    label_toggle.param.watch(lambda e: show_labels_stream.event(show_labels=e.new), 'value')

    # --- Ice-map "live" switches (OFF by default; flip on to make a map react
    # to source selection rather than always showing the full catalogue) ---
    h2o_live_switch = pn.widgets.Switch(value=False, name='H₂O live')
    co2_live_switch = pn.widgets.Switch(value=False, name='CO₂ live')
    co_live_switch  = pn.widgets.Switch(value=False, name='CO live')
    h2o_live_switch.param.watch(lambda e: ice_live.event(h2o_live=e.new), 'value')
    co2_live_switch.param.watch(lambda e: ice_live.event(co2_live=e.new), 'value')
    co_live_switch.param.watch (lambda e: ice_live.event(co_live=e.new),  'value')

    # --- Search-by-ID ---
    search_bar = pn.widgets.TextInput(
        name='Search by ID (comma-separated)',
        placeholder='e.g. 3, 17, 42', width=240)

    def search_selected_indices(search_id):
        cat = get_cat_with_pixels(image_display.filter_name)
        if not search_id:
            selected_indices.event(selected_indices=[])
            return
        try:
            search_ids = [int(s.strip()) for s in search_id.split(',') if s.strip().isdigit()]
            indices = cat[cat['ID'].isin(search_ids)].index.tolist()
            selected_indices.event(selected_indices=indices)
        except Exception:
            selected_indices.event(selected_indices=[])
    search_bar.param.watch(
        lambda e: search_selected_indices(e.new.strip()) if e and e.new and e.new.strip()
                  else selected_indices.event(selected_indices=[]),
        'value')

    # --- Photometry threshold ---
    search_phot_bar = pn.widgets.TextInput(
        name='F410M Phot > (mJy)', placeholder='threshold', width=160)

    def search_phot_selected_indices(threshold_str):
        cat = get_cat_with_pixels(image_display.filter_name)
        try:
            threshold = float(threshold_str)
            indices = cat[cat['F410M_Aper_Phot_mJy'] > threshold].index.tolist()
            selected_indices.event(selected_indices=indices)
        except Exception:
            selected_indices.event(selected_indices=[])
    search_phot_bar.param.watch(
        lambda e: search_phot_selected_indices(e.new.strip()) if e and e.new and e.new.strip()
                  else selected_indices.event(selected_indices=[]),
        'value')

    # --- Download with custom filename ---
    filename_input = pn.widgets.TextInput(
        name='Download filename', value='iMi_selected_sources', width=220)

    def _resolved_filename():
        name = (filename_input.value or '').strip() or 'iMi_selected_sources'
        if not name.lower().endswith('.csv'):
            name += '.csv'
        return name

    def _download_payload():
        cat = get_cat_with_pixels(image_display.filter_name)
        idx = selected_indices.selected_indices
        df = cat.iloc[idx].reset_index() if idx else cat.reset_index()
        return io.BytesIO(df.to_csv(index=False).encode('utf-8'))

    download_button = pn.widgets.FileDownload(
        label='Download Data', button_type='success', width=220,
        filename=_resolved_filename(), callback=_download_payload,
    )
    filename_input.param.watch(
        lambda e: setattr(download_button, 'filename', _resolved_filename()), 'value')

    # Esc -> clear selection + reset search inputs (do not feedback-loop the
    # search bar's own watcher: setting .value to '' triggers it, which calls
    # selected_indices.event([]) again — harmless but redundant).
    def _on_esc(event):
        if event.new == 0:
            return
        selected_indices.event(selected_indices=[])
        if search_bar.value:
            search_bar.value = ''
        if search_phot_bar.value:
            search_phot_bar.value = ''
    esc_clearer.param.watch(_on_esc, 'pressed')

    # ==================================================================
    # RGB-builder widgets (declared after the regular widgets so we can
    # reference filter selects above; used in the rgb_card below)
    # ==================================================================
    rgb_r_select = pn.widgets.Select(
        name='Red channel', options=AVAILABLE_FILTERS,
        value='F410M' if 'F410M' in AVAILABLE_FILTERS else AVAILABLE_FILTERS[0],
        width=140)
    rgb_g_select = pn.widgets.Select(
        name='Green channel', options=AVAILABLE_FILTERS,
        value='F250M' if 'F250M' in AVAILABLE_FILTERS else AVAILABLE_FILTERS[0],
        width=140)
    rgb_b_select = pn.widgets.Select(
        name='Blue channel', options=AVAILABLE_FILTERS,
        value='F140M' if 'F140M' in AVAILABLE_FILTERS else AVAILABLE_FILTERS[0],
        width=140)
    rgb_button = pn.widgets.Button(
        name='Build RGB', button_type='primary', width=140)

    def _rgb_view(_clicks):
        if not _clicks:
            return pn.pane.Markdown(
                "Choose three filters and click **Build RGB**.",
                styles={'color': '#555', 'padding': '20px'},
            )
        return pn.pane.HoloViews(
            make_rgb_image(rgb_r_select.value, rgb_g_select.value, rgb_b_select.value),
            sizing_mode='fixed',
        )
    rgb_view = pn.bind(_rgb_view, rgb_button.param.clicks)

    # ==================================================================
    # Layout: light, Optima-styled. The Sky View card is permanent and
    # hosts the controls in three tidy rows. All collapsible cards open
    # by default so every plot is visible at once.
    # ==================================================================
    def _control_row(heading, *widgets):
        """Labelled row of widgets used in the sky-card's control bar."""
        return pn.Column(
            pn.pane.Markdown(
                f"###### {heading}",
                margin=(0, 0, -8, 4),
                styles={'color': '#3b4a73', 'letter-spacing': '0.6px',
                        'text-transform': 'uppercase', 'font-size': '11px'},
            ),
            pn.Row(*widgets, sizing_mode='stretch_width'),
            sizing_mode='stretch_width',
        )

    sky_card = pn.Card(
        pn.Column(
            _control_row('Image Controls',
                         filter_select, stretch_select, cmap_select, label_toggle),
            _control_row('Selection',
                         search_bar, search_phot_bar),
            # Export row hidden while ENABLE_EXPORT is False (code kept).
            *([_control_row('Export', filename_input, download_button)] if ENABLE_EXPORT else []),
            pn.layout.Divider(margin=(10, 0)),
            # Image fills the left column (about 55%); on the right, the
            # spectrum and optical-depth plots sit above the table.
            pn.Row(
                pn.Column(pn.pane.HoloViews(sky_view, sizing_mode='stretch_width'),
                          sizing_mode='stretch_width', styles={'flex': '55 1 0', 'min-width': '0'}),
                pn.Column(pn.pane.HoloViews(spectrum_map, sizing_mode='stretch_width'),
                          pn.pane.HoloViews(od_spectrum_map, sizing_mode='stretch_width'),
                          column_table_title, column_table, column_table_note,
                          sizing_mode='stretch_width', styles={'flex': '45 1 0', 'min-width': '0'}),
                sizing_mode='stretch_width',
            ),
            sizing_mode='stretch_width',
        ),
        title='Sky View, Spectra & Column Densities',
        collapsible=False, hide_header=False,
        sizing_mode='stretch_width',
        css_classes=['imi-card', 'imi-card-main'],
    )

    def _fill(plot, **kwargs):
        """Plot pane taking an equal share of its row's width."""
        return pn.pane.HoloViews(plot, sizing_mode='stretch_width',
                                 styles={'flex': '1 1 0', 'min-width': '0'}, **kwargs)

    ice_maps_card = pn.Card(
        pn.Row(
            pn.Column('**H₂O respond to selection**', h2o_live_switch),
            pn.Column('**CO₂ respond to selection**', co2_live_switch),
            pn.Column('**CO respond to selection**',  co_live_switch),
        ),
        # linked_axes=False: keep the maps' cropped range instead of the
        # sky image's full range.
        pn.Row(*[_fill(m, linked_axes=False) for m in (h2o_n_map, co2_n_map, co_n_map)],
               sizing_mode='stretch_width'),
        title='Ice Column Density Maps',
        collapsible=True, collapsed=False,
        sizing_mode='stretch_width',
        css_classes=['imi-card'],
    )

    correlations_card = pn.Card(
        pn.Accordion(
            ('H₂ vs Ice Column Density',
             pn.Row(*[_fill(m) for m in (scatter_H2O, scatter_CO2, scatter_CO)],
                    sizing_mode='stretch_width')),
            ('Ice vs Ice Column Density',
             pn.Row(*[_fill(m) for m in (scatter_H2O_CO2, scatter_H2O_CO, scatter_CO2_CO)],
                    sizing_mode='stretch_width')),
            active=[0, 1],   # both panels open by default
            sizing_mode='stretch_width',
        ),
        title='Correlation Plots',
        collapsible=True, collapsed=False,
        sizing_mode='stretch_width',
        css_classes=['imi-card'],
    )

    rgb_card = pn.Card(
        pn.Row(rgb_r_select, rgb_g_select, rgb_b_select, rgb_button,
               sizing_mode='stretch_width'),
        rgb_view,
        title='RGB Composite Image Builder',
        collapsible=True, collapsed=False,
        sizing_mode='stretch_width',
        css_classes=['imi-card'],
    )

    instructions_card = pn.Card(
        pn.pane.Markdown(f"""
        ### Welcome to iMi — the ice Mapping interface

        > **Disclaimer:** {IMAGE_DISCLAIMER}

        - Hover a source to reveal its ID, RA, Dec, ice and H₂ column densities.
        - Click on the source markers (not the ID labels) to show its spectrum and OD spectrum.
        - Hold **Shift** and click on multiple sources to overlay their spectra.
        - Use the lasso tool (right-hand toolbar) to select a region; switch back to the pan tool to leave lasso mode.
        - Press **Esc** anywhere to clear the current selection and reset search inputs.
        - Use **Image Controls** to pick a different JWST filter, change the stretch, or swap the colormap.
        - In **Ice Column Density Maps**, the per-species switches choose whether the interpolated map reacts to your current source selection (off = full catalogue).
        - The **table** below the spectra lists ice and H₂ column densities for the selected sources, or for every source when nothing is selected. Each value is in the unit shown in its column header (e.g. 10¹⁸ cm⁻²), with its upper and lower errors stacked beside it.
        - Sources whose N(H₂O) is shown in **orange with a †** in the table only partly cover the H₂O band: their N(H₂O) comes from an H₂O template fitted to the covered part of the band. Both spectrum panels show that template as a dashed line in the source's colour (with its baseline in the flux panel), alongside the measured (partial) spectrum.
        - Use the **RGB Composite Image Builder** (bottom of the page) to combine three filters into a colour image (asinh stretch, 0.5–99.5 percentile clip).
        - Use the switch in the header to move between this **Smith+2025** view and the full **IceAge catalogue** view.
        """, sizing_mode='stretch_width'),
        title='Instructions',
        collapsible=True, collapsed=False,
        sizing_mode='stretch_width',
        css_classes=['imi-card'],
    )

    # Optima everywhere; soft-cream backdrop; clean white cards. No dark mode.
    light_css = """
    :root {
        --imi-bg:        #ffffff;
        --imi-bg-soft:   #fbf8f1;
        --imi-card:      #ffffff;
        --imi-border:    #d9d3c4;
        --imi-text:      #1f2a44;
        --imi-text-dim:  #5a6580;
        --imi-accent:    #0b3d91;
        --imi-accent-2:  #c39a3b;
    }
    /* Apply Optima to EVERY element on the page. Bokeh and several Panel
       widgets set their own font-family inline, so we use the universal
       selector + !important to win every cascade. Plot canvases get the
       font via the bokeh hook (in Python), since CSS can't reach SVG/Canvas
       text inside the plot. */
    html, body, .bk-root, .bk-root *,
    .pn-MaterialTemplate, .pn-MaterialTemplate *,
    .mdc-drawer, .mdc-drawer *,
    .mdc-top-app-bar, .mdc-top-app-bar *,
    .mdc-typography, .mdc-typography *,
    .bk-Card, .bk-Card *,
    .markdown, .markdown *, .bk-Markdown, .bk-Markdown *,
    .bk-clearfix, .bk-clearfix *,
    h1, h2, h3, h4, h5, h6, p, li, a, span, div, label, button, input, select {
        font-family: 'Optima', 'Optima-Regular', 'URW Classico',
                     Candara, 'Trebuchet MS', sans-serif !important;
        font-feature-settings: 'liga', 'kern';
    }
    html, body, .bk-root, .pn-MaterialTemplate, .mdc-drawer,
    .mdc-top-app-bar, .mdc-typography {
        background: var(--imi-bg) !important;
        color: var(--imi-text) !important;
    }
    /* Markdown body text inside cards — make headings + paragraphs distinct
       and properly spaced. */
    .bk-Markdown h1, .bk-Markdown h2, .bk-Markdown h3,
    .markdown h1, .markdown h2, .markdown h3 {
        color: var(--imi-text) !important;
        font-weight: 600;
        letter-spacing: 0.4px;
        margin-top: 4px;
    }
    .bk-Markdown p, .bk-Markdown li, .markdown p, .markdown li {
        color: var(--imi-text) !important;
        font-size: 14.5px;
        line-height: 1.55;
    }
    /* Header bar */
    .mdc-top-app-bar, header, .pn-MaterialTemplate header {
        background: linear-gradient(90deg, #0b3d91 0%, #143b75 100%) !important;
        color: #fdf6e3 !important;
        font-family: 'Optima', 'Optima-Regular', 'URW Classico',
                     Candara, sans-serif !important;
        letter-spacing: 1px;
    }
    .mdc-top-app-bar__title, header .title {
        font-weight: 600 !important;
        font-size: 19px !important;
    }
    /* Cards: clean white panels with a faint cosmic gold-edge accent */
    .imi-card.bk-Card, .imi-card .card {
        background: var(--imi-card) !important;
        border: 1px solid var(--imi-border) !important;
        border-radius: 12px !important;
        box-shadow:
            0 1px 2px rgba(20, 30, 80, 0.04),
            0 8px 24px rgba(20, 30, 80, 0.06) !important;
        margin-bottom: 16px;
    }
    .imi-card-main.bk-Card {
        border-top: 3px solid var(--imi-accent) !important;
        box-shadow:
            0 1px 2px rgba(11, 61, 145, 0.10),
            0 12px 30px rgba(11, 61, 145, 0.10) !important;
    }
    .imi-card .card-header,
    .imi-card .bk-Card-header,
    .imi-card .card-title {
        color: var(--imi-text) !important;
        font-family: 'Optima', 'Optima-Regular', sans-serif !important;
        font-weight: 600;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        font-size: 13px;
    }
    /* Widget polish */
    .bk-input, .bk input[type='text'], select.bk-input,
    .bk-input-group input, .bk-input-group select {
        background: #ffffff !important;
        border: 1px solid var(--imi-border) !important;
        color: var(--imi-text) !important;
        border-radius: 8px !important;
        font-family: 'Optima', 'Optima-Regular', sans-serif !important;
    }
    .bk-input:focus {
        border-color: var(--imi-accent) !important;
        box-shadow: 0 0 0 2px rgba(11, 61, 145, 0.18) !important;
        outline: none !important;
    }
    label, .bk-input-group label {
        color: var(--imi-text-dim) !important;
        font-family: 'Optima', 'Optima-Regular', sans-serif !important;
        font-size: 12px;
        letter-spacing: 0.5px;
    }
    /* Buttons */
    .bk-btn, button.bk-btn {
        font-family: 'Optima', 'Optima-Regular', sans-serif !important;
        border-radius: 8px !important;
        border: 1px solid var(--imi-border) !important;
        font-weight: 500;
        letter-spacing: 0.4px;
    }
    .bk-btn-primary {
        background: linear-gradient(180deg, #1a4ea3, #0b3d91) !important;
        color: #fdf6e3 !important;
        border: 1px solid #0b3d91 !important;
    }
    .bk-btn-success {
        background: linear-gradient(180deg, #2f7757, #1f5c41) !important;
        color: #fdf6e3 !important;
        border: 1px solid #1f5c41 !important;
    }
    /* Bokeh plot frames pick up the page background cleanly */
    .bk-Canvas, .bk-canvas { background: transparent !important; }
    """
    pn.config.raw_css.append(light_css)

    return pn.Column(
        esc_clearer,
        instructions_card,
        sky_card,
        ice_maps_card,
        correlations_card,
        rgb_card,          # least-used feature, kept at the bottom
        sizing_mode='stretch_width',
    )


def make_catalogue_view():
    """IceAge source catalogue view: sky image with every catalogued source,
    and the photometry table beside it. Selecting in either highlights the
    same sources in the other. Returns a Panel Column."""
    _BLUE = MARKER_BLUE
    _SELECTED = '#1f9d55'

    @lru_cache(maxsize=1)
    def raw_cat():
        cat = pd.read_pickle(IA_CATALOGUE_PATH).reset_index(drop=True)
        cat['_idx'] = cat.index
        return cat

    @lru_cache(maxsize=8)
    def cat_with_pixels(filter_name):
        cat = raw_cat().copy()
        x, y = get_wcs(filter_name).world_to_pixel_values(cat['RA'].values, cat['Dec'].values)
        cat['x_pix'], cat['y_pix'] = x, y
        cat['ra_ax'], cat['dec_ax'] = pix_to_sky(x, y)
        return cat

    # ---- Streams -----------------------------------------------------------
    class SelectedIndices(hv.streams.Stream):
        selected_indices = hv.param.List(default=[], doc="Selected _idx values")
    selected_stream = SelectedIndices(selected_indices=[], transient=False)

    class ImageDisplay(hv.streams.Stream):
        filter_name = hv.param.String(default=DEFAULT_FILTER)
        stretch = hv.param.String(default="eq_hist")
        cmap = hv.param.String(default="gist_heat")
    image_display = ImageDisplay()

    class ShowLabels(hv.streams.Stream):
        show_labels = hv.param.Boolean(default=False)
    show_labels_stream = ShowLabels()

    esc_clearer = EscClearer()

    # ---- Sky image ---------------------------------------------------------
    def plot_image_raw(filter_name=DEFAULT_FILTER, *args, **kwargs):
        return sky_image(get_img_data(filter_name))

    def style_image(plot, filter_name=DEFAULT_FILTER, stretch="eq_hist",
                    cmap="gist_heat", *args, **kwargs):
        return plot.opts(
            cnorm=stretch, cmap=cmap, colorbar=True,
            responsive=True, aspect=IMAGE_ASPECT, invert_xaxis=True,
            title=f"JWST {filter_name} — IceAge", framewise=True, bgcolor='white',
            hooks=[keep_full_field_reset],
        )

    img_dmap = regrid(hv.DynamicMap(plot_image_raw, streams=[image_display]),
                      precompute=True).apply(style_image, streams=[image_display])

    # ---- Source markers: stars for stellar sources, hexagons for extended.
    # Selection is drawn from a per-row `selflag` column rather than Bokeh's
    # own selection styling, so it repaints correctly whichever side (sky or
    # table) the selection came from.
    def _markers(stellar, marker, sizes, alphas):
        def plot(selected_indices, filter_name=DEFAULT_FILTER, *args, **kwargs):
            cat = cat_with_pixels(filter_name)
            sub = cat[cat['stellar_flag'] == stellar].copy()
            sub['selflag'] = sub['_idx'].isin(set(selected_indices))
            return hv.Points(sub, kdims=[RA_DIM, DEC_DIM],
                             vdims=['_idx', 'ID', 'RA', 'Dec', 'selflag']).opts(
                marker=marker,
                size=hv.dim('selflag').categorize({True: sizes[0], False: sizes[1]}),
                line_color=hv.dim('selflag').categorize({True: _SELECTED, False: _BLUE}),
                alpha=hv.dim('selflag').categorize({True: 1.0, False: alphas}),
                fill_alpha=0, line_width=1.5,
                tools=['tap', 'lasso_select', 'hover'],
                hover_tooltips=[('ID', '@ID'), ('RA', '@RA{0.000000}'),
                                ('Dec', '@Dec{0.000000}'),
                                ('Type', 'Stellar' if stellar else 'Extended')],
            )
        return plot

    stellar_dmap = hv.DynamicMap(_markers(True, 'star', (16, 11), 0.4),
                                 streams=[selected_stream, image_display])
    extended_dmap = hv.DynamicMap(_markers(False, 'hex', (13, 8), 0.35),
                                  streams=[selected_stream, image_display])

    def plot_base_labels(show_labels=False, filter_name=DEFAULT_FILTER, *args, **kwargs):
        cat = cat_with_pixels(filter_name)
        return hv.Labels(cat if show_labels else cat.iloc[0:0],
                         kdims=[RA_DIM, DEC_DIM], vdims=['ID']).opts(
            text_color=MARKER_BLUE, text_font_size='9pt', yoffset=LABEL_YOFFSET)

    def plot_sel_labels(selected_indices=[], filter_name=DEFAULT_FILTER, *args, **kwargs):
        cat = cat_with_pixels(filter_name)
        sel = cat[cat['_idx'].isin(selected_indices)] if selected_indices else cat.iloc[0:0]
        return hv.Labels(sel, kdims=[RA_DIM, DEC_DIM], vdims=['ID']).opts(
            text_color=_SELECTED, text_font_size='11pt', text_font_style='bold', yoffset=LABEL_YOFFSET)

    base_labels = hv.DynamicMap(plot_base_labels, streams=[show_labels_stream, image_display])
    sel_labels = hv.DynamicMap(plot_sel_labels, streams=[selected_stream, image_display])

    # Each marker type has its own tap/lasso stream; merge each with whatever
    # of the other type is already selected so one doesn't clear the other.
    def _on_marker_select(stellar):
        def handler(index=[]):
            cat = cat_with_pixels(image_display.filter_name)
            sub = cat[cat['stellar_flag'] == stellar].reset_index(drop=True)
            pool = set(sub['_idx'])
            new = {int(sub.iloc[i]['_idx']) for i in index if i < len(sub)}
            kept = {i for i in selected_stream.selected_indices if i not in pool}
            selected_stream.event(selected_indices=list(new | kept))
        return handler

    hv.streams.Selection1D(source=stellar_dmap).add_subscriber(_on_marker_select(True))
    hv.streams.Selection1D(source=extended_dmap).add_subscriber(_on_marker_select(False))

    sky_view = img_dmap * stellar_dmap * extended_dmap * base_labels * sel_labels

    # ---- Photometry table (fluxes before AB magnitudes) ---------------------
    # Each flux / magnitude column shows its error stacked beside it, like
    # the column-density table; the error columns themselves are hidden.
    titles = {'stellar_flag': 'stellar', 'classification': 'classification',
              'saturated': 'saturated'}
    formatters = {'RA': NumberFormatter(format='0.000000'),
                  'Dec': NumberFormatter(format='0.000000')}
    hidden = ['_idx']
    for f in ICEAGE_FILTERS:
        flux, ferr = f'IA_{f}_flux_circ3', f'IA_{f}_fluxerr_circ3'
        mag, merr = f'IA_{f}_abmag', f'IA_{f}_abmag_err'
        titles[flux] = f'{f} flux (mJy)'
        titles[mag] = f'{f} mag (AB)'
        formatters[flux] = HTMLTemplateFormatter(
            template=value_with_errors_template(ferr, ferr, 'sig3', 'sig2'))
        formatters[mag] = HTMLTemplateFormatter(
            template=value_with_errors_template(merr, merr, 'fixed2'))
        hidden += [ferr, merr]

    tabulator = pn.widgets.Tabulator(
        raw_cat(),
        pagination='remote', page_size=20,
        selectable='checkbox',
        hidden_columns=hidden,
        frozen_columns=['ID'],
        show_index=False,
        titles=titles, formatters=formatters,
        height=TABLE_HEIGHT + 2 * SPECTRUM_HEIGHT, sizing_mode='stretch_width',
        stylesheets=[":host .tabulator { font-size: 13px; }"
                     ":host .tabulator-cell { line-height: 1.1; padding: 4px 4px; }"
                     + value_with_errors_css(14, 10.5)],
    )

    # Table <-> sky selection sync (guarded so the two don't loop).
    _in_sync = [False]

    def _sync_table_from_stream(**kw):
        if _in_sync[0]:
            return
        _in_sync[0] = True
        try:
            sel = set(kw.get('selected_indices', selected_stream.selected_indices))
            tabulator.selection = [i for i, idx in enumerate(tabulator.value['_idx']) if idx in sel]
        finally:
            _in_sync[0] = False
    selected_stream.add_subscriber(_sync_table_from_stream)

    def _on_table_select(event):
        if _in_sync[0]:
            return
        _in_sync[0] = True
        try:
            df = tabulator.value
            selected_stream.event(
                selected_indices=[int(df.iloc[i]['_idx']) for i in event.new if i < len(df)])
        finally:
            _in_sync[0] = False
    tabulator.param.watch(_on_table_select, 'selection')

    # ---- Widgets -----------------------------------------------------------
    filter_select = pn.widgets.Select(name='JWST Filter', options=AVAILABLE_FILTERS,
                                      value=DEFAULT_FILTER, width=140)
    stretch_select = pn.widgets.Select(name='Stretch', options=STRETCH_OPTIONS,
                                       value='eq_hist', width=120)
    cmap_select = pn.widgets.Select(name='Colormap', options=CMAP_OPTIONS,
                                    value='gist_heat', width=140)

    def _on_image_change(event):
        image_display.event(filter_name=filter_select.value,
                            stretch=stretch_select.value, cmap=cmap_select.value)
        flux_input.name = f'{filter_select.value} flux > (mJy)'
    for w in (filter_select, stretch_select, cmap_select):
        w.param.watch(_on_image_change, 'value')

    label_toggle = pn.widgets.Toggle(name='Show/Hide ID Labels', value=False,
                                     button_type='primary', width=170)
    label_toggle.param.watch(lambda e: show_labels_stream.event(show_labels=e.new), 'value')

    search_bar = pn.widgets.TextInput(name='Search by ID (comma-separated)',
                                      placeholder='e.g. 3, 17, 42', width=240)

    def _search_by_id(text):
        ids = {int(s.strip()) for s in (text or '').split(',') if s.strip().isdigit()}
        cat = raw_cat()
        selected_stream.event(
            selected_indices=cat[cat['ID'].isin(ids)]['_idx'].tolist() if ids else [])
    search_bar.param.watch(lambda e: _search_by_id(e.new), 'value')

    flux_input = pn.widgets.TextInput(name=f'{DEFAULT_FILTER} flux > (mJy)',
                                      placeholder='threshold', width=170)

    def _search_by_flux(text):
        try:
            threshold = float(text)
        except (TypeError, ValueError):
            selected_stream.event(selected_indices=[])
            return
        cat = raw_cat()
        col = f'IA_{image_display.filter_name}_flux_circ3'
        selected_stream.event(selected_indices=cat[cat[col] > threshold]['_idx'].tolist())
    flux_input.param.watch(lambda e: _search_by_flux(e.new), 'value')

    filename_input = pn.widgets.TextInput(name='Download filename',
                                          value='iMi_IceAge_sources', width=220)

    def _resolved_filename():
        name = (filename_input.value or '').strip() or 'iMi_IceAge_sources'
        return name if name.lower().endswith('.csv') else name + '.csv'

    def _download_payload():
        cat = raw_cat()
        idx = selected_stream.selected_indices
        df = cat[cat['_idx'].isin(idx)] if idx else cat
        return io.BytesIO(df.drop(columns=['_idx']).to_csv(index=False).encode('utf-8'))

    download_button = pn.widgets.FileDownload(
        label='Download Data', button_type='success', width=220,
        filename=_resolved_filename(), callback=_download_payload)
    filename_input.param.watch(
        lambda e: setattr(download_button, 'filename', _resolved_filename()), 'value')

    def _on_esc(event):
        if event.new == 0:
            return
        selected_stream.event(selected_indices=[])
        for w in (search_bar, flux_input):
            if w.value:
                w.value = ''
    esc_clearer.param.watch(_on_esc, 'pressed')

    # ---- Layout ------------------------------------------------------------
    def _control_row(heading, *widgets):
        return pn.Column(
            pn.pane.Markdown(f"###### {heading}", margin=(0, 0, -8, 4),
                             styles={'color': '#3b4a73', 'letter-spacing': '0.6px',
                                     'text-transform': 'uppercase', 'font-size': '11px'}),
            pn.Row(*widgets, sizing_mode='stretch_width'),
            sizing_mode='stretch_width',
        )

    instructions_card = pn.Card(
        pn.pane.Markdown(f"""
        ### IceAge source catalogue

        > **Disclaimer:** {IMAGE_DISCLAIMER}

        - **Stellar sources** are shown as **star markers**, **extended sources** as **hexagons**.
        - Click a marker to select it; hold **Shift** to select several. Use the lasso tool (right-hand toolbar) to select a region.
        - Selections stay in sync between the sky view and the photometry table: tick rows in the table to highlight them on the sky.
        - **Search by ID** selects sources by catalogue ID; **flux >** selects every source brighter than a threshold in the current filter.
        - Press **Esc** to clear the selection and reset the search boxes.
        - The table lists fluxes (mJy) first, followed by AB magnitudes.
        """, sizing_mode='stretch_width'),
        title='Instructions',
        collapsible=True, collapsed=False,
        sizing_mode='stretch_width',
        css_classes=['imi-card'],
    )

    sky_card = pn.Card(
        pn.Column(
            _control_row('Image Controls', filter_select, stretch_select, cmap_select, label_toggle),
            _control_row('Selection', search_bar, flux_input),
            # Export row hidden while ENABLE_EXPORT is False (code kept).
            *([_control_row('Export', filename_input, download_button)] if ENABLE_EXPORT else []),
            pn.layout.Divider(margin=(10, 0)),
            # Same split as the Smith+2025 view: image left, table right.
            pn.Row(
                pn.Column(pn.pane.HoloViews(sky_view, sizing_mode='stretch_width'),
                          sizing_mode='stretch_width', styles={'flex': '55 1 0', 'min-width': '0'}),
                pn.Column(pn.pane.Markdown('**Photometry catalogue**', margin=(0, 5)),
                          tabulator,
                          sizing_mode='stretch_width', styles={'flex': '45 1 0', 'min-width': '0'}),
                sizing_mode='stretch_width',
            ),
            sizing_mode='stretch_width',
        ),
        title='Sky View & Photometry',
        collapsible=False,
        sizing_mode='stretch_width',
        css_classes=['imi-card', 'imi-card-main'],
    )

    return pn.Column(esc_clearer, instructions_card, sky_card, sizing_mode='stretch_width')


VIEWS = {
    'Smith+2025': make_smith2025_view,
    'IceAge catalogue': make_catalogue_view,
}


def make_app():
    """One page, two views. A toggle in the header swaps the main area. Each
    view is built the first time it is shown and then kept, so switching back
    is instant and keeps its selection, zoom and widget settings."""
    built = {}

    def get_view(name):
        if name not in built:
            built[name] = VIEWS[name]()
        return built[name]

    view_toggle = pn.widgets.RadioButtonGroup(
        options=list(VIEWS), value='Smith+2025',
        button_type='light', button_style='outline', margin=(12, 10),
        stylesheets=[":host .bk-btn { color: #fdf6e3 !important; background: transparent !important;"
                     " border-color: rgba(253,246,227,0.6) !important; }"
                     ":host .bk-btn.bk-active { background: #fdf6e3 !important; color: #0b3d91 !important; }"],
    )
    main = pn.Column(get_view(view_toggle.value), sizing_mode='stretch_width')
    view_toggle.param.watch(lambda e: setattr(main, 'objects', [get_view(e.new)]), 'value')

    template = pn.template.MaterialTemplate(
        title='iMi — ice Mapping interface',
        logo=str(LOGO_PATH), favicon=str(LOGO_PATH),
        header_background='#0b3d91',
        header_color="#ffffff",
        header=[view_toggle],
    )
    template.main.append(main)
    return template


app = make_app()
app.servable()
