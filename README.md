# iMi — the ice Mapping interface

> [!TIP]
> ### ▶ Try iMi in your browser: **[imi-iceage.fly.dev](https://imi-iceage.fly.dev)**
> No installation, no Python and no data downloads: open the link and start exploring.
> If nobody has used it for a while, the first page can take a few seconds to wake up.

iMi is an interactive viewer for the JWST NIRCam WFSS ice survey of
[Smith et al. 2025, *Nature Astronomy*](https://www.nature.com/articles/s41550-025-02511-z)
(DOI: [10.1038/s41550-025-02511-z](https://doi.org/10.1038/s41550-025-02511-z)).
For each of the 44 background sources it links the source's **position on the sky**, its
**spectrum and optical depth**, and its **H₂O, CO₂, CO and H₂ column densities**, so you
can see how the ice changes across the cloud.

![The Smith+2025 view](docs/gifs/00_overview.gif)

> [!IMPORTANT]
> **The images shown are for demonstration purposes only.** Each one is a downsampled,
> quick-look combination of the IceAge (JWST GO 1309) per-observation mosaics for that
> filter. All measurements (spectra, column densities, photometry) come from the
> per-observation data reduced with the JWST pipeline, not from these images.

> [!NOTE]
> In the coldest, densest parts of molecular clouds, much of the carbon and oxygen freezes
> onto dust grains as ice, mainly H₂O, CO₂ and CO. Each background star behind the
> Chamaeleon I cloud gives one sight line through the cloud, and the depth of the ice
> absorption bands in its spectrum gives the ice column density along that line. With JWST
> NIRCam WFSS, Smith et al. (2025) measured all three ices towards 44 background stars in
> a ~6.2 arcmin² region around the cloud's densest core. This one dataset tripled the number
> of background stars with all three ices measured, at a median spatial resolution of
> ~2,000 AU. H₂O is the most abundant ice, typically about twice the other two combined.
> Together, these three ices lock up about half of the available oxygen. Comparing with
> Herschel N(H₂) shows how the ice changes with cloud density.

---

## Run it on your own computer

The [online version](https://imi-iceage.fly.dev) needs no setup. To run your own copy
instead (for example, to work offline or change the code), you need **Python 3.12**
(tested with 3.12.2).

```bash
git clone https://github.com/zzzlsss/iMi.git
cd iMi
pip install -r requirements.txt
panel serve IceAge_visualisation_app.py --show
```

The app opens in your browser. Use the switch in the header to move between the
**Smith+2025** view (the ice survey) and the **IceAge catalogue** view (photometry for
the whole field).

---

## A four-step tour of the Smith+2025 view

The tour follows two sources: **77**, the brightest of the 44 at 4.1 µm, and **285**,
one of the faintest. They sit close together on the sky.

> [!IMPORTANT]
> **Sources 77 and 273 are NIR38 and J110621**, the two background stars whose ices were
> inventoried with JWST by [McClure et al. 2023, *Nature Astronomy*, 7, 431](https://doi.org/10.1038/s41550-022-01875-w).
> They are the same stars: iMi uses the source IDs of
> [Smith et al. 2025](https://doi.org/10.1038/s41550-025-02511-z), where **77 = NIR38** and
> **273 = J110621**. Type `77, 273` into **Search by ID** to find them.

### 1. Find the sources on the sky

Every star marker is a source with measured ice column densities; its ID is written above
it (toggle with **Show/Hide ID Labels**). Scroll over the image to zoom in, then hover over
a marker to see its RA, Dec and column densities without selecting it. The **Reset**
button in the toolbar zooms back out to the full field.

![Hovering over sources 77 and 285](docs/gifs/01_find_sources.gif)

### 2. Compare a bright and a faint source

Click **77**, then hold **Shift** and click **285**. Both spectra are overlaid (flux on
top, optical depth below) and the table narrows to the two selected sources. 285 is
about 75× fainter than 77 at 4.1 µm, and its column densities carry noticeably larger
uncertainties (for CO, roughly ten times larger). Press **Esc** at any time to clear
your selection.

![Selecting sources 77 and 285](docs/gifs/02_bright_vs_faint.gif)

> [!NOTE]
> Column densities come from the optical depth, τ = −ln(F_obs / F_cont), so they depend
> both on the measured flux in the band and on the continuum baseline beneath it. The
> baseline is fitted with Gaussian process regression, tied to continuum points on either
> side of each band. The uncertainties come from recomputing the column density for 1,000
> baseline realisations and taking the 95% confidence interval. For a faint source, the
> noise becomes comparable to stellar photospheric features, so the baseline, and therefore
> the column density, is less well constrained. CO suffers most because its band is narrow
> and much weaker than CO₂, so only a few spectral elements set its depth. This is why 285
> has CO uncertainties about ten times larger than 77 (NIR38, S/N ≈ 140). CO₂ is
> less affected because, as its band is saturated in almost all sources, its column density
> is derived from the band wings.

> [!TIP]
> Sources marked in **orange with a †** in the table only partly cover the H₂O band.
> Their N(H₂O) comes from an H₂O template fitted to the part of the band that is
> covered. Both spectrum panels show that template as a dashed line in the source's
> colour on top of the measured (partial) spectrum, and the flux panel also shows the
> baseline used with it.

![Selecting two partial-coverage sources](docs/gifs/06_partial_h2o.gif)

> [!NOTE]
> 11 of the 44 sources lie near the edge of the F322W2 filter footprint, so their
> spectra cover only part of the 3 µm H₂O band. For these, nine unsaturated H₂O bands
> measured outside the mapped region serve as templates. Each template is fitted to
> the observed 3.17–3.29 µm range in flux, which also gives the continuum, and then
> scaled to the partial optical depth spectrum. N(H₂O) is the area under the best
> fitting scaled template. The uncertainties come from the spread of the fitted templates
> rather than the 95% confidence interval used elsewhere. These values therefore assume
> the band shape matches the templates where it is not observed, and are best treated as
> less certain than fully covered measurements. All 11 lie on the western side of the field,
> at relatively low N(H₂).

### 3. Map the ice across a region

Pick the **lasso** tool from the sky view's toolbar and draw around a group of sources.
The table and spectra update to that group. In **Ice Column Density Maps**, turn on a
species' *respond to selection* switch to re-interpolate its map over just the selected
sources (off = all 44). Press **Esc** to clear the selection.

![Lasso selection and live ice maps](docs/gifs/03_lasso_ice_maps.gif)

> [!NOTE]
> Ice column densities broadly follow the Herschel H₂ contours, peaking towards the densest
> region around the Class 0 protostar Cha MMS1. The ratios also change with density: CO₂/H₂O
> rises from ~0.15 in the least dense parts of the field to ~0.4 in the densest. CO/H₂O peaks
> in the same dense regions, with two more high-CO/H₂O spots along a dense dust ridge ~5,000
> and ~10,000 AU southwest of Cha MMS1, the second close to a possible prestellar core. The
> paper's maps are built by natural-neighbour interpolation between the 44 pencil-beam sight
> lines (iMi's maps use cubic interpolation). Structure finer than the source spacing is not resolved, and each
> measurement integrates through the whole cloud. Background stars also become sparser towards
> the densest region, because the high extinction hides them. The paper's maps were masked
> beyond 4,000 AU from any source and clipped to the outermost sources, so values far from a
> source, or near the edge of the field, should be treated with caution.

### 4. Relate ice to gas

The **Correlation Plots** compare each ice with N(H₂) and with each other. Your current
selection is highlighted, so you can see where 77 and 285 (or a lassoed region) fall
relative to the rest of the sample.

![Correlation plots with a selection](docs/gifs/04_correlations.gif)

> [!NOTE]
> Overall, there is more ice where there is more H₂ (dust), but the relationship is not linear.
> Above A_V ≈ 22 (taking A_V = 10⁻²¹ N(H₂)), the measured ice columns fall below the linear trend
> fitted at lower extinction, so N(H₂) alone cannot predict the ice column. The ice–ice correlations
> seen in earlier studies across many clouds still hold here at column densities ten times higher,
> but the slopes are steeper. For CO₂ against H₂O, the slope is 0.31 ± 0.02 here compared with 0.20
> in the literature. The median CO₂/H₂O and CO/H₂O are 29% and 34%, against 17% and 27% in earlier
> samples. H₂O forms on the grains, while CO freezes out from the gas, mostly as the cloud gets denser.
> CO₂ can form early in H₂O-rich ice or later in CO-rich ice. The extra CO₂ at the highest densities
> suggests that, as CO freeze-out gets well underway, additional CO₂ forms within the CO ice.
> One caveat: N(H₂) comes from Herschel dust emission at 18″ resolution, while each ice measurement
> is a single narrow sight line, so the two do not sample exactly the same material.

At the bottom of the page, the **RGB Composite Image Builder** combines any three
filters into a colour image.

---

## The IceAge catalogue view

A sky view of the full IceAge catalogue with the photometry table beside it. Stars are
stellar sources and hexagons are extended sources. Selecting in the sky highlights the
row in the table and vice versa; **Search by ID** and the flux threshold narrow the
selection. Fluxes are in mJy, followed by AB magnitudes, each with its errors stacked
beside it.

![The IceAge catalogue view](docs/gifs/05_catalogue_view.gif)

---

## Controls

Each plot has a toolbar on its right-hand side.

| Control | What it does |
| --- | --- |
| **Pan** (cross arrows) | Drag to move around the plot. |
| **Box zoom** | Drag a rectangle to zoom into it. |
| **Wheel zoom** | Scroll to zoom in and out (sky view and maps). |
| **Tap** | Click a marker to select it. |
| **Lasso** | Draw around markers to select them. Switch back to Pan to leave lasso mode. |
| **Hover** | Shows a source's details under the cursor. |
| **Save** | Downloads the plot as a PNG. |
| **Reset** | Restores the original zoom. |
| **Shift + click** | Adds sources to the selection. |
| **Esc** | Clears the selection and the search boxes. |
| **Image Controls** | Change the filter, stretch and colour map of the sky image. |
| **Show/Hide H₂ Contours** | Overlays Herschel N(H₂) contours on the sky image; hover over a contour to read its level. |

---

## Data

The app reads everything from `IceAge_Original_Data/`:

| File | Contents |
| --- | --- |
| `Smith2025_Data_public.pkl` | Positions, F410M photometry, spectra, baselines, optical depths and H₂O, CO₂, CO and H₂ column densities for the 44 Smith+2025 sources. |
| `IA_science_catalogue_public.pkl` | IceAge photometry (positions, fluxes in mJy, AB magnitudes). |
| `IA_<FILTER>_img_data.npy`, `IA_<FILTER>_WCS.pkl` | Demonstration images and their WCS for F140M, F150W, F182M, F200W, F410M and F430M (see the note at the top). |
| `HGBS_ChaI_H2_column_density.npz` | Herschel Gould Belt Survey N(H₂) map of Cha I (18″ resolution), resampled onto the image grid for the contour overlay. |

### Data availability

- **Smith+2025 column densities:** published as a table in
  [Smith et al. 2025](https://www.nature.com/articles/s41550-025-02511-z).
- **IceAge NIRCam photometry catalogue:**
  [doi:10.5281/zenodo.15921387](https://doi.org/10.5281/zenodo.15921387) (CC BY 4.0)
- **IceAge NIRCam WFSS spectra:**
  [zenodo.org/records/15920870](https://zenodo.org/records/15920870)

All of these are also available by contacting me directly at
[zls.astro.96@gmail.com](mailto:zls.astro.96@gmail.com).
Please read the usage notes on each Zenodo record before using the data for science.
The files in `IceAge_Original_Data/` are trimmed copies made for this app.

The **H₂ column density contours** use the Herschel Gould Belt Survey (HGBS) high-resolution
N(H₂) map of Chamaeleon I, from the HGBS archive (`gouldbelt-herschel.cea.fr/archives`;
[André et al. 2010](https://ui.adsabs.harvard.edu/abs/2010A%26A...518L.102A);
[Alves de Oliveira et al. 2014](https://ui.adsabs.harvard.edu/abs/2014A%26A...568A..98A)).

---

## Citation

If you use iMi or its data, please cite:

> Smith, Z. L. et al. 2025, *Nature Astronomy*,
> [doi:10.1038/s41550-025-02511-z](https://doi.org/10.1038/s41550-025-02511-z)

If you use the H₂ column density contours, please also cite the HGBS papers:
André et al. 2010, *A&A*, 518, L102, and Alves de Oliveira et al. 2014, *A&A*, 568, A98.

The same details are in [`CITATION.cff`](CITATION.cff), which GitHub turns into a
**Cite this repository** button (APA and BibTeX) on the repository page.

---

## Licence

The **code** in this repository is released under the [MIT licence](LICENSE).

The **data** in `IceAge_Original_Data/` are not covered by the MIT licence. They come
from Smith et al. 2025 and the IceAge Zenodo records listed under
[Data availability](#data-availability), and are shared under the licences of those
sources (CC BY 4.0 for the photometry catalogue). Please cite Smith et al. 2025 and the
Zenodo records if you use them. The Herschel N(H₂) map (`HGBS_ChaI_H2_column_density.npz`)
is a resampled copy of a Herschel Gould Belt Survey product, shared under the survey's
terms: please cite André et al. 2010 and Alves de Oliveira et al. 2014 if you use it.

## Contact

Questions, bugs or data requests: [zls.astro.96@gmail.com](mailto:zls.astro.96@gmail.com),
or open an issue on GitHub.
