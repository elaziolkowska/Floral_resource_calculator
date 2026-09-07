<p align="center">
  <img src="notebooks/assets/floral.png" height="100">
</p>

# Floral Resource Calculator (FRC Tool)

The **Floral Resource Calculator (FRC Tool)** is a Python-based tool for calculating daily nectar, sugar and pollen production at the species, habitat (flora) and landscape levels, delivered as an interactive web application powered by **Voilà**.

**Contact:** Ziółkowska Elżbieta — e.ziolkowska@uj.edu.pl

---

## 📦 Project Description

The FRC Tool integrates data on pollen, nectar and sugar quantities produced by individual floral units with information on floral unit density, flowering phenology, habitat plant composition, and habitat configuration within a landscape. This enables prediction of the spatio-temporal availability of floral resources at three spatial scales:

- **Species level** — daily production curves for individual plant species, plus year-by-year trends in flowering start and end dates (DOY shift analysis)
- **Habitat level** — production aggregated across all plants within a habitat type
- **Landscape level** — production weighted by habitat area shares within a real landscape, including interactive animated seasonal maps

Flowering phenology is modelled using a two-stage Growing Degree Day (GDD) approach — a separate model for flowering onset and for flowering duration — driven by automatically-fetched ERA5-Land temperature data (via Open-Meteo), site-specific temperature records, or bypassed entirely when observed phenological dates are provided. Every species carries a **phenology model reliability label** for each stage, visible at the point of species selection.

---

## 📁 Project Structure

```
Floral_resource_calculator/
│
├── Data/
│   ├── Input_data/
│   │   ├── habitats/                        ← habitat plant composition CSV files
│   │   ├── test_habitat/                    ← example habitat input files
│   │   ├── test_landscape/                  ← example landscape raster and description files
│   │   ├── test_phenology/                  ← example temperature and phenology CSV files
│   │   ├── species_lookup.csv               ← species IDs, names, genus, family
│   │   ├── FRC_phenology_input.csv     ← two-stage GDD parameters + reliability labels
│   │   ├── production_per_floral_unit.csv   ← pollen/nectar/sugar production per floral unit
│   │   ├── floral_unit_density.csv          ← floral unit density per species
│   │   ├── habitats_list.csv                ← list of defined habitat types
│   │   └── Supplementary_GDD_modelling_results.xlsx  ← per-species GDD model fit diagnostics (why a species' reliability label is what it is)
│   └── Output_data/                         ← simulation results saved here
│
├── src/                                     ← Python source modules
│   ├── env_utils.py
│   ├── floral_resource_modelling.py
│   ├── io_utils.py
│   ├── preprocessing.py
│   ├── raster_visualization.py
│   ├── report_html.py
│   ├── visualization.py
│   └── calibration_density_overlay.png
│
├── docker-compose.yml                       ← Docker launch config (see below)
├── Dockerfile
├── requirements.txt                         ← human-edited pip dependency list (unpinned)
├── requirements-lock.txt                    ← fully pinned lockfile — this is what Docker actually installs from
├── environment.yml                          ← conda dependencies (used by conda install, see below)
├── FRC_manual.pdf                           ← comprehensive user manual with worked examples
│
└── notebooks/
    ├── FRC_voila.ipynb                      ← launch this with Voilà
    ├── setup_utils.py
    └── assets/
        └── floral.png
```

---

## ⚙️ Installation

Two options are available: **Docker** (recommended — no Python setup required) or **conda** (traditional).

### 1. Download the project

Download or clone the entire `Floral_resource_calculator` folder from GitHub.

---

## 🐳 Option A — Docker (recommended)

No Python installation needed.

### 2a. Install Docker Desktop

**Windows:**

1. Download Docker Desktop from [https://www.docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop).
2. Run the installer. When prompted, leave "Use WSL 2 instead of Hyper-V" checked (the default).
3. Restart your computer if asked.
4. Open Docker Desktop from the Start menu. Wait for the whale icon in the system tray
   (bottom-right, near the clock) to stop animating and show a steady icon — the engine can
   take a minute or two to start.
5. Confirm it's working by opening PowerShell and running:
   ```
   docker ps
   ```
   An empty table (no error) means Docker is ready.

**macOS/Linux:** Download and install Docker Desktop from the link above and start it; no
virtualization setup is normally required on these platforms.

#### If you get "virtualization support not detected" (Windows, personal machine)

This means the CPU virtualization feature (Intel VT-x / AMD-V) that Docker needs isn't turned
on yet. You can usually fix this yourself on a personal machine:

**Step 1 — Check what's actually disabled**

Open Task Manager → **Performance** tab → **CPU**. Look near the bottom for "Virtualization":
- If it says **Enabled**, the hardware/BIOS is fine and the problem is a missing Windows
  feature — skip to Step 3.
- If it says **Disabled**, enable it in the BIOS first — continue to Step 2.

**Step 2 — Enable virtualization in BIOS/UEFI (only if Task Manager showed "Disabled")**

1. Restart your computer.
2. As it boots, press the key for your BIOS/UEFI setup (commonly `F2`, `Del`, `F10`, or `Esc` —
   check your PC/motherboard manual if unsure).
3. Look for **Intel VT-x**, **Virtualization Technology**, **AMD-V**, or **SVM Mode** — usually
   under "CPU Configuration" or "Advanced".
4. Enable it, then save and exit (often `F10`).
5. Windows boots normally. Re-check Task Manager to confirm it now shows "Enabled".

**Step 3 — Enable required Windows features**

Open PowerShell **as Administrator** and run:
```
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
```
Then **restart your computer** — required for this to take effect.

**Step 4 — Set WSL2 as default and update it**

After restarting, in PowerShell run:
```
wsl --set-default-version 2
wsl --update
wsl --status
```

**Step 5 — Start Docker Desktop again**

Open Docker Desktop; it should now start cleanly. Confirm with `docker ps`.

If it still fails, check Windows Security → **Device Security** → **Core Isolation** and
temporarily disable "Memory Integrity" — it can occasionally conflict with Docker's
virtualization even when everything above is correctly enabled.

### 3a. Build and launch

```bash
cd path/to/Floral_resource_calculator
docker compose up --build   # first time (downloads image, ~few minutes)
docker compose up           # subsequent launches
```

The included `docker-compose.yml` automatically mounts your local `Data/Input_data`
and `Data/Output_data` folders into the container — so simulation results are saved directly
back to `Data/Output_data` on your own computer.

> **Maintainer note:** the Docker build installs from `requirements-lock.txt`, not `requirements.txt`.
> If you add or change a package, update `requirements.txt` first, then regenerate the lockfile
> (e.g. from a working environment: `pip freeze > requirements-lock.txt`) — otherwise the Docker
> build won't pick up the change.

### 4a. Open the application

```
http://127.0.0.1:8866
```
> Use `127.0.0.1` rather than `localhost` — on some Windows/Docker setups, `localhost` does not
> resolve correctly to the container even though the app is running fine.

To stop: `docker compose down`

If port 8866 is already used on your machine, edit `docker-compose.yml`, change `"8866:8866"`
to e.g. `"8867:8866"`, then open `http://127.0.0.1:8867` instead.

---

## 🐍 Option B — conda (traditional)

### 2b. Install Anaconda or Miniconda

- **Anaconda:** [https://www.anaconda.com/download](https://www.anaconda.com/download)
- **Miniconda:** [https://docs.conda.io/en/latest/miniconda.html](https://docs.conda.io/en/latest/miniconda.html)

### 3b. Open the conda terminal

- **Windows:** open **Anaconda Prompt** from the Start menu
- **macOS/Linux:** open **Terminal**

### 4b. Create and activate the environment

```bash
cd path/to/Floral_resource_calculator
conda env create -f environment.yml
conda activate FRC_environment
```

> ⚠️ **Windows users — rasterio:** `environment.yml` installs `rasterio` via conda-forge, which resolves GDAL linking correctly on Windows in most cases. If launching the app (step 6b) fails with `ImportError: DLL load failed... The specified procedure could not be found`, see *If you get a rasterio "DLL load failed" error* right after the launch step below — this is almost always caused by QGIS or another GDAL install on your system PATH, not by this environment itself.

### 5b. Launch the Voilà application

```bash
cd path/to/Floral_resource_calculator/notebooks
voila FRC_voila.ipynb --show_tracebacks=True
```

> Tracebacks are enabled by default here so that if something goes wrong, you see the actual
> Python error instead of Voilà's generic "There was an error when executing cell" message —
> match whatever you see against the Troubleshooting section below.

#### If you get a rasterio "DLL load failed" error

If the traceback shown in your browser ends with something like:

```
ImportError: DLL load failed while importing _base: The specified procedure could not be found.
```

this means Windows loaded a GDAL DLL from **somewhere other than this conda environment** — most
commonly from a QGIS or standalone OSGeo4W installation on your system PATH. rasterio scans your
entire PATH for anything named `gdal*.dll` when it starts up, and if an older, incompatible GDAL
from QGIS/OSGeo4W gets found, Windows may load functions from that one instead of the matching
one installed in your conda environment — even though your environment itself is set up correctly.

**Step 1 — Confirm this is the cause**

With your environment active, run:
```powershell
where.exe gdal*.dll
```
If this lists more than one file — especially anything under `C:\OSGeo4W64\` or a QGIS install
folder, alongside the one under `...\anaconda3\envs\<your_env_name>\Library\bin\` — that's the
conflict.

**Step 2 — Strip the conflicting folder from PATH, but only within this environment**

This keeps QGIS/OSGeo4W working normally everywhere else on your system; it only changes what
this specific conda environment sees.

```powershell
mkdir "$env:CONDA_PREFIX\etc\conda\activate.d" -Force
@'
$env:Path = ($env:Path -split ';' | Where-Object { $_ -notlike '*OSGeo4W*' }) -join ';'
'@ | Out-File -FilePath "$env:CONDA_PREFIX\etc\conda\activate.d\strip_osgeo_path.ps1" -Encoding utf8
```

**Step 3 — Reactivate and relaunch**

```powershell
conda deactivate
conda activate <your_env_name>
where.exe gdal*.dll
```
This should now list only the `gdal.dll` inside your conda environment's own folder. Re-run
`voila FRC_voila.ipynb --show_tracebacks=True` — the import should now succeed.

> If you don't have QGIS/OSGeo4W installed but still see this error, run `where.exe gdal*.dll` anyway
> — the same conflict can come from another conda environment's `Library\bin` being on PATH. Adjust
> the `-notlike` filter above to match whatever folder shows up instead of `*OSGeo4W*`.

Open `http://localhost:8866` in your browser.

---

## 🖥️ Using the FRC Tool

The application is organised into six steps. A comprehensive user manual with worked examples at every level is included in this repository as [`FRC_manual.pdf`](FRC_manual.pdf). Brief step descriptions are also shown inline in the application.

### Step 0 — Environment setup
Confirms all required input files are found. If any item shows ❌, check that your data directory is complete.

### Step 1 — Phenology data source
Choose how flowering dates are determined:

- **Open-Meteo (auto-fetch)** — two-stage GDD model driven by daily temperature fetched automatically from Open-Meteo's ERA5-Land reanalysis (global coverage, ~0.1°, from 1950) — the same climate data source the phenology models were calibrated against. No file upload needed and works anywhere in the world. Drag the map marker or type coordinates directly. Data source: Open-Meteo, CC BY 4.0.
- **Temperature CSV** — two-stage GDD model using site-specific daily temperatures (semicolon-separated; columns: `Day`, `Month`, `Year`, `TempMean`). Example in `Input_data/test_phenology/`.
- **Observed phenology CSV** — measured dates used directly, bypassing the GDD model entirely; simulations restricted to plants in the file (semicolon-separated; columns: `Plant`, `Year`, `Fstart_DOY`, `Fend_DOY`, `Fstartpeak_DOY`, `Fendpeak_DOY`). Example in `Input_data/test_phenology/`.

> **Peak-phase timing:** for the two GDD-modelled sources above (not Observed phenology CSV, which supplies real peak dates directly), when the peak phase starts and ends within the flowering window defaults to 27.5% / 72.5% of flowering length — calculated as the mean across Jachuła et al.'s field observations. This can be overridden per species via two **optional** columns in `FRC_phenology_input.csv`: `PEAK_START_FRACTION` and `PEAK_END_FRACTION`. Leave blank to use the default; fill in for a species where you have a better basis for its actual peak timing.

### Step 2 — Simulation years
Pre-filled with the year range covered by your phenology source. DOY shift trend plots require at least 5 years.

### Step 3 — Level of analysis and phenology model quality
Select the spatial level. At all levels, a **Phenology model quality filter** is available. Each species' onset and end stage each carry a reliability tier — reliable > low confidence > assumed default > poor fit — and the filter options progressively exclude the weaker tiers:

- **All species** — include all simulatable species (default)
- **Poor fit excluded** — exclude species where either stage has a poor fit (negative cross-validated R²)
- **Assumed default excluded** — exclude species where either stage had too few observations for a real fit and fell back to a literature-based default temperature
- **Poor fit and assumed default excluded** — exclude both of the above; only reliable and low-confidence fits remain
- **Reliable only** — only species where both stages have a real, well-supported fit

The filter counts update dynamically to reflect only species present in the selected habitat(s). At **Habitat** and **Landscape** level, a live preview line ("N of M species will be used…") updates instantly as soon as you change the habitat selection or the filter dropdown — no confirmation step needed. At **Species** level, the same dropdown instead narrows which species appear in the pick-list below it, live as you change it; you still choose the exact species to simulate from that list yourself.

> **Filter logic:** a species is included only if **both** the onset and the duration stage meet the selected quality level.

### Step 4 — Resource distribution
Sets the **share of a plant's total seasonal production** allocated to each flowering phase — beginning, peak, end — directly implementing the *f* term of Equation 1 (Jachuła et al. 2021). Defaults: **15% / 70% / 15%**. The three values are automatically scaled to sum to 100%, so entering e.g. `15/70/15` or `0.15/0.70/0.15` gives the same result. Because each phase's share is spread evenly across that phase's own length (not a fixed rate multiplier), the split holds regardless of how long each phase actually turns out to be, and the daily curve sums to the full nominal total (production per floral unit × density) rather than only part of it.

### Step 5 — Run simulation
Click **▶ Run simulation**. For each plant, the predicted flowering start and end DOY per simulated year is printed alongside the reliability label. Results appear below with an interactive plot panel and download buttons — one CSV per resource, with the exact set of variants (totals vs. by-species/habitat breakdowns) depending on the level; see `FRC_manual.pdf` for the full breakdown of what each file contains.

---

## 📊 Output visualisations

| Plot type | Species | Habitat | Landscape |
|---|:---:|:---:|:---:|
| Daily production | ✓ | ✓ | ✓ |
| Daily shares | — | ✓ | ✓ |
| Pie contributions | — | ✓ | ✓ |
| Comparison / Production contributions | — | ✓ | ✓ |
| Flowering start DOY trend (OLS) | ✓ | — | — |
| Flowering end DOY trend (OLS) | ✓ | — | — |
| Spatio-temporal animation | — | — | ✓ |
| Landscape snapshot (single day) | — | — | ✓ |

The **spatio-temporal animation** and **landscape snapshot** (landscape level, raster input only — not available with a precomputed habitat-areas CSV) both show resource production across the landscape as a heatmap.

- **Animation**: click **Generate animation** to build daily frames across a chosen DOY range and step (Daily/Every 3 days/Weekly/Bi-weekly), then **🖼️ Display animation** to view them with Play/Pause and a scrub slider. Generating also auto-saves a self-contained `.gif` to the output folder — no separate save step needed. The interactive view has no hover tooltips (it's a plain image swapped per frame, not an interactive plot).
- **Landscape snapshot**: the same idea for exactly one day — click **Generate plot** for an immediate, interactive Plotly figure with hover text (habitat name + production value) and a camera-icon toolbar button to save it as a PNG. No separate display step or auto-saved file.

---

## 🗂️ Input Data Format Reference

| File | Separator | Required columns | Optional columns |
|---|---|---|---|
| `species_lookup.csv` | `,` | `SPECIES_ID`, `SPECIES_NAME`, `genus`, `family` | — |
| `FRC_phenology_input.csv` | `,` | `PlantNo`, `Tbase_start`, `GDD_start`, `Tbase_duration`, `Tupper_duration`, `GDD_duration`, `RELIABILITY_start`, `RELIABILITY_end` | `PEAK_START_FRACTION`, `PEAK_END_FRACTION` — per-species override of the default 27.5%/72.5% peak-timing split (see Step 1 above). Leave blank to use the default. |
| `production_per_floral_unit.csv` | `;` | `PlantNo`, `Plant`, `Pollen_ug`, `Nectar_ug`, `Sugar_ug` | — |
| `floral_unit_density.csv` | `;` | `PlantNo`, `Plant`, `Density` | — |
| `habitats_list.csv` | `;` | `Habitat_code`, `Habitat_name`, `RGB` | — |
| Temperature CSV | `;` | `Day`, `Month`, `Year`, `TempMean` | — |
| Phenology CSV | `;` | `Plant`, `Year`, `Fstart_DOY`, `Fend_DOY`, `Fstartpeak_DOY`, `Fendpeak_DOY` | — |
| Habitat description CSV | `;` or `,` | `Value`, `Hab`, `LE_name`, `RGB` | — |
| Habitat plant composition CSV | `;` | `Plant`, `AverageCover` | — |
| Precomputed landscape CSV | `;` or `,` | `hab`, `count`, `area`, `share` | — |

---

## 🔧 Troubleshooting

> Both launch methods now run with `--show_tracebacks=True` by default, so if something breaks
> you'll see the actual Python error directly in the browser instead of the generic "There was
> an error when executing cell" message. Match what you see against the entries below.

**Docker: "virtualization support not detected" on startup** — see the detailed walkthrough
under *Option A — Docker → If you get "virtualization support not detected"* above.

**Docker: app doesn't load in browser but the container is running** — try
`http://127.0.0.1:8866` instead of `http://localhost:8866`; this is a known Docker
Desktop/Windows quirk unrelated to the app itself.

**Docker: port 8866 already in use** — change host port in `docker-compose.yml` (e.g. `"8867:8866"`) and open `http://127.0.0.1:8867`.

**Docker: rebuild after code changes** — run `docker compose up --build`.

**conda: Voilà does not open** — try `voila FRC_voila.ipynb --port=8867` or open `http://localhost:8867` manually.

**`rasterio` import error on Windows ("DLL load failed... specified procedure could not be found")** — see the
detailed walkthrough under *If you get a rasterio "DLL load failed" error* below.

**`ipyleaflet` map not rendering** — run `jupyter nbextension enable --py --sys-prefix ipyleaflet`.

**`ModuleNotFoundError` for any FRC module** — ensure Voilà is launched from the `notebooks/` directory.

**Landscape aggregation fails with "No share for habitats"** — habitat codes in the raster description CSV must exactly match those in `habitats_list.csv`.

**Animation is very slow or produces a large file** — use a coarser frame step (Every 3 days or Weekly) and/or narrow the DOY range. Rasters larger than 300×300 pixels are automatically downsampled.

**Kernel dies during simulation** — reduce year range or species selection; a very large combination of species × years can use significant memory.

---

## 📚 References

- [Voilà Documentation](https://voila.readthedocs.io/)
- [Jupyter Notebook Documentation](https://jupyter.org/documentation)
- [Anaconda User Guide](https://docs.anaconda.com/)
- [Open-Meteo Historical Weather API](https://open-meteo.com/)

---

## 📖 How to Cite

If you use this tool, please cite:

> Ziółkowska, E. (2026). *Floral Resource Calculator (FRC) Tool* (v1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.22643445

[![DOI](https://zenodo.org/badge/1013040044.svg)](https://doi.org/10.5281/zenodo.22643445)

---

## 📄 License

This tool is released under the [MIT License](LICENSE) — see the `LICENSE` file for the full text.

The MIT license covers the *code*. Some bundled reference data have their own terms:
- Weather fetched via **Open-Meteo: Coordinates** (ERA5-Land reanalysis) is licensed **CC BY 4.0** by [Open-Meteo](https://open-meteo.com/) and is fetched live from their API, not redistributed here.
- Species-level phenology, production, and density parameters (`Data/Input_data/`) were derived from the published methodology and field observations cited above (Jachuła et al. 2021) — please cite that work if you reuse this data independently of the tool.

---

© 2026 — Floral Resource Calculator (FRC Tool)
