<p align="center">
  <img src="notebooks/assets/floral.png" height="100">
</p>

# Floral Resource Calculator (FRC Tool)

The **Floral Resource Calculator (FRC Tool)** is a Python-based tool for calculating daily nectar, sugar and pollen production at the species, habitat (flora) and landscape levels, delivered as an interactive web application powered by **Voilà**.

**Contact:** Ziółkowska Elżbieta – e.ziolkowska@uj.edu.pl

**Who is it for?** The FRC Tool is a research and scenario-analysis tool for ecologists, landscape and environmental analysts who want to estimate how much pollen, nectar and sugar plants, habitats and landscapes can supply through the season. Its results are *model estimates*, not field measurements: where they support practical decisions, read them together with the reliability labels and the limitations described in *Intended use and limitations* below. No programming is needed to use the application.

---

## 📦 Project Description

The FRC Tool integrates data on pollen, nectar and sugar quantities produced by individual floral units with information on floral unit density, flowering phenology, habitat plant composition, and habitat configuration within a landscape. This enables prediction of the spatio-temporal availability of floral resources at three spatial scales:

- **Species level** – daily production curves for individual plant species, plus year-by-year trends in flowering start and end dates (DOY shift analysis)
- **Habitat level** – production aggregated across all plants within a habitat type (62 predefined habitats; you can also add your own, or test a scenario by editing the species composition of a predefined habitat)
- **Landscape level** – production weighted by habitat area shares within a real landscape, including interactive animated seasonal maps

Flowering phenology is modelled using a two-stage Growing Degree Day (GDD) approach – a separate model for flowering onset and for flowering duration – driven by automatically-fetched ERA5-Land temperature data (via Open-Meteo), site-specific temperature records, or bypassed entirely when observed phenological dates are provided. Every species carries a **phenology model reliability label** for each stage, visible at the point of species selection.

---

## ⚠️ Intended use and limitations

(Also described in Section 1.7 of [`FRC_manual.pdf`](https://raw.githubusercontent.com/elaziolkowska/Floral_resource_calculator/main/FRC_manual.pdf).)

- **Species coverage.** The tool can simulate the species for which production per floral unit, floral unit density and a phenology model are all available (200 of the 417 entries in the production file, which has 415 distinct `PlantNo` values; two entries are second infraspecific entries that share the `PlantNo` of their species). Other species in a habitat's composition are listed as not simulatable, with the reason, and do not contribute.
- **Trees and shrubs.** Floral unit abundance of trees and shrubs is expressed per m² of ground fully occupied by the species (full crown cover). For 23 species it was derived from per-tree counts and crown projection area or from another basis, mostly from few trees at a single site. For insect-pollinated trees and shrubs this probably overestimates the resources per unit area, and the oak values (*Quercus robur*, *Q. petraea*, *Q. pubescens*) are particularly uncertain. Treat tree-dominated results as upper estimates (see Supplementary Information, Sections S2.2 and S6 of the accompanying manuscript).
- **What changes with place and year.** Temperature drives *when* a species flowers (start, end and the peak phase), so location and year change the shape and timing of the daily curve. The amount released per species follows from production per floral unit, and floral unit density, which are fixed species-level values in the tool; so the seasonal total of a species does not change with temperature, only its distribution over the season.
- **Phenology reliability.** Flowering dates are predicted with a two-stage GDD model calibrated on ERA5-Land temperature. Each species carries a reliability label per stage (reliable, low confidence, assumed default, poor fit, no valid fit; species labelled no data, bimodal or unstable selection cannot be simulated); the *Phenology model quality filter* removes weaker tiers from the calculation (it limits which species are used; it is not a species picker).
- **Habitat composition.** A habitat is described by the cover of its species; the cover of a habitat can add up to more than 100 % where vegetation layers overlap. A habitat you modify in the application is a scenario, not a description of real vegetation. The tool does not model competition between species.
- **Landscape level.** Habitat totals are weighted by their area share; area without a defined habitat contributes nothing, and pixels with the raster's NoData value (for example the corners outside a circular clip) are not counted in the landscape area.
- **Values.** Daily values are in mg per m² per day. Pie charts show relative shares, not absolute amounts.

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
│   │   ├── FRC_phenology_input.csv          ← two-stage GDD parameters + reliability labels
│   │   ├── production_per_floral_unit.csv   ← pollen/nectar/sugar production per floral unit
│   │   ├── floral_unit_density.csv          ← floral unit density per species
│   │   ├── habitats_list.csv                ← list of defined habitat types
│   │   └── Supplementary_GDD_modelling_results.xlsx  ← per-species GDD model fit diagnostics, 7 sheets: README, Combined_summary, Onset_full, Duration_full, Methods_notes, Reliability_labels, Column_dictionary (why a species' reliability label is what it is)
│   └── Output_data/                         ← simulation results (CSV, GIF, log files) saved here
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
├── requirements-lock.txt                    ← fully pinned lockfile – this is what Docker actually installs from
├── environment.yml                          ← conda dependencies (used by conda install, see below)
├── FRC_manual.pdf                           ← comprehensive user manual with worked examples
├── CITATION.cff                             ← how to cite the tool
├── LICENSE                                  ← MIT License (code)
├── README.md / README.html                  ← this file
│
└── notebooks/
    ├── FRC_voila.ipynb                      ← launch this with Voilà
    ├── setup_utils.py
    └── assets/
        └── floral.png
```

---

## ⚙️ Installation

Two options are available: **Docker** (recommended – no Python setup required) or **conda** (traditional).

### 1. Download the project

Get the whole `Floral_resource_calculator` folder from GitHub – all of it, not single files:

- **Without Git (simplest):** on the repository page click the green **Code** button → **Download ZIP**, then unzip it (right-click → *Extract All* on Windows). Do not run the tool from inside the zip file.
- **With Git:** `git clone https://github.com/elaziolkowska/Floral_resource_calculator.git`

Put the folder somewhere you can write to (for example `Documents` or `D:\Projects`); results are saved inside it. You need an internet connection for the installation and, later, for the Open-Meteo weather download and the map.

Which option? If you can install Docker Desktop on your computer, use **Option A**. If you cannot (for example no administrator rights, or an institutional policy), use **Option B**.

---

## 🐳 Option A – Docker (recommended)

No Python installation needed.

### 2a. Install Docker Desktop

> **Do I need a Docker account?** No account is needed to run the tool: when Docker Desktop asks you to sign in, you can skip it (by default Docker Desktop can be used without signing in, unless your institution enforces sign-in). Docker Desktop is free for personal use, education and small organisations; larger organisations need a paid plan under Docker's licence terms, so if you use a university or company computer, check your IT department's policy. If Docker is not an option, use the conda route (Option B) instead.

**Windows:**

1. Download Docker Desktop from [https://www.docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop).
2. Run the installer. When prompted, leave "Use WSL 2 instead of Hyper-V" checked (the default).
3. Restart your computer if asked.
4. Open Docker Desktop from the Start menu. Wait for the whale icon in the system tray
   (bottom-right, near the clock) to stop animating and show a steady icon – the engine can
   take a minute or two to start.
5. Confirm it's working by opening PowerShell and running:
   ```
   docker ps
   ```
   An empty table (no error) means Docker is ready.

**macOS/Linux:** Download and install Docker Desktop from the link above and start it; no
virtualization setup is normally required on these platforms.

> **First-time Windows setup can take a while.** Docker needs hardware virtualization and the Windows WSL 2 feature; this is a one-time job per computer but may need a restart or two. To avoid repeated restarts, work through the steps below in order and restart only when a step asks for it. On recent Windows 10/11, running `wsl --install` in PowerShell as Administrator enables the required Windows features and installs WSL in one go (one restart). Docker is the most demanding part of the installation; once it works, later launches are a single command.

#### If you get "virtualization support not detected" (Windows, personal machine)

This means the CPU virtualization feature (Intel VT-x / AMD-V) that Docker needs isn't turned
on yet. You can usually fix this yourself on a personal machine:

**Step 1 – Check what's actually disabled**

Open Task Manager → **Performance** tab → **CPU**. Look near the bottom for "Virtualization":
- If it says **Enabled**, the hardware/BIOS is fine and the problem is a missing Windows
  feature – skip to Step 3.
- If it says **Disabled**, enable it in the BIOS first – continue to Step 2.

**Step 2 – Enable virtualization in BIOS/UEFI (only if Task Manager showed "Disabled")**

1. Restart your computer.
2. As it boots, press the key for your BIOS/UEFI setup (commonly `F2`, `Del`, `F10`, or `Esc` -
   check your PC/motherboard manual if unsure).
3. Look for **Intel VT-x**, **Virtualization Technology**, **AMD-V**, or **SVM Mode** – usually
   under "CPU Configuration" or "Advanced".
4. Enable it, then save and exit (often `F10`).
5. Windows boots normally. Re-check Task Manager to confirm it now shows "Enabled".

**Step 3 – Enable required Windows features**

Open PowerShell **as Administrator** and run:
```
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
```
Then **restart your computer** – required for this to take effect.

**Step 4 – Set WSL2 as default and update it**

After restarting, in PowerShell run:
```
wsl --set-default-version 2
wsl --update
wsl --status
```

**Step 5 – Start Docker Desktop again**

Open Docker Desktop; it should now start cleanly. Confirm with `docker ps`.

If it still fails, check Windows Security → **Device Security** → **Core Isolation** and
temporarily disable "Memory Integrity" – it can occasionally conflict with Docker's
virtualization even when everything above is correctly enabled.

### 3a. Build and launch

**Before you start:** Docker Desktop is open and its engine is running (steady whale icon; the first start can take a minute or two), and you have the project folder from step 1.

**Where do I type these commands?** Not inside Docker Desktop. Its *Builds* section and its built-in assistant (*Gordon*) are not needed and do not start the tool – a common first mistake is to click *Builds* because the instruction says “build”. Docker Desktop only needs to be **open and running** (steady whale icon). The commands below are typed in a terminal window opened **in the project folder**:

- **Windows:** open the `Floral_resource_calculator` folder in File Explorer, click into the address bar at the top, type `powershell` and press Enter. A PowerShell window opens already in the right folder.
- **macOS:** right-click the `Floral_resource_calculator` folder → *New Terminal at Folder* (or open Terminal and `cd` to the folder).
- **Linux:** open a terminal in the folder (or `cd` to it).

Then type (or paste) the following and press Enter:

```bash
docker compose up --build   # first time (downloads and builds the image, a few minutes)
docker compose up           # subsequent launches
```

The first build downloads and installs everything the tool needs, takes several minutes (longer on a slow connection) and prints a lot of text; that is normal. The tool is ready when the terminal shows a line like `Voilà is running at:` followed by an address. Leave this terminal window open while you use the tool – closing it stops the tool. If Windows asks about network access (firewall), allow it.

If you see an error such as *“cannot connect to the Docker daemon”* or *“error during connect”*, Docker Desktop is not running yet: start it, wait for the steady whale icon, and repeat the command. If PowerShell says `docker` is not recognized, close and reopen PowerShell (or restart the computer) after the Docker installation.

The included `docker-compose.yml` mounts your local `Data/Output_data` and `Data/Input_data` folders into the container. Simulation results (CSV files, animations, log files) are therefore saved directly to `Data/Output_data` on your own computer, and habitats you keep with **Save to habitat list** are stored in `Data/Input_data` on your computer and are still there after the container is removed or rebuilt. Edited input files are used without rebuilding.

> **Maintainer note:** the Docker build installs from `requirements-lock.txt`, not `requirements.txt`.
> If you add or change a package, update `requirements.txt` first, then regenerate the lockfile
> (e.g. from a working environment: `pip freeze > requirements-lock.txt`) – otherwise the Docker
> build won't pick up the change.

### 4a. Open the application

Open a web browser and go to:

```
http://127.0.0.1:8866
```
Loading the page the first time can take 10–30 seconds. When it appears you see the tool's logo and the six steps; **Step 0** should show ✅ for all input files (see *First run* below).

> Use `127.0.0.1` rather than `localhost` – on some Windows/Docker setups, `localhost` does not
> resolve correctly to the container even though the app is running fine.

To stop: press `Ctrl+C` in the terminal window, then run `docker compose down`. To use the tool again later: open Docker Desktop, open a terminal in the project folder and run `docker compose up` (no `--build` needed unless the code changed).

If port 8866 is already used on your machine, edit `docker-compose.yml`, change `"8866:8866"`
to e.g. `"8867:8866"`, then open `http://127.0.0.1:8867` instead.

---

## 🐍 Option B – conda (traditional)

### 2b. Install Anaconda or Miniconda

- **Anaconda:** [https://www.anaconda.com/download](https://www.anaconda.com/download)
- **Miniconda:** [https://docs.conda.io/en/latest/miniconda.html](https://docs.conda.io/en/latest/miniconda.html)

### 3b. Open the conda terminal

- **Windows:** open **Anaconda Prompt** from the Start menu
- **macOS/Linux:** open **Terminal**

### 4b. Create and activate the environment

In the conda terminal, go to the project folder (on Windows, if the folder is on another drive, use `cd /d D:\path\to\Floral_resource_calculator`). Creating the environment downloads many packages and can take 10 minutes or more; it is done only once.

```bash
cd path/to/Floral_resource_calculator
conda env create -f environment.yml
conda activate FRC_environment
```

> ⚠️ **Windows users – rasterio:** `environment.yml` installs `rasterio` via conda-forge, which resolves GDAL linking correctly on Windows in most cases. If launching the app (step 5b) fails with `ImportError: DLL load failed... The specified procedure could not be found`, see *If you get a rasterio "DLL load failed" error* right after the launch step below – this is almost always caused by QGIS or another GDAL install on your system PATH, not by this environment itself.

### 5b. Launch the Voilà application

```bash
cd path/to/Floral_resource_calculator/notebooks
voila FRC_voila.ipynb --show_tracebacks=True
```

> Tracebacks are enabled by default here so that if something goes wrong, you see the actual
> Python error instead of Voilà's generic "There was an error when executing cell" message -
> match whatever you see against the Troubleshooting section below.

#### If you get a rasterio "DLL load failed" error

If the traceback shown in your browser ends with something like:

```
ImportError: DLL load failed while importing _base: The specified procedure could not be found.
```

this means Windows loaded a GDAL DLL from **somewhere other than this conda environment** – most
commonly from a QGIS or standalone OSGeo4W installation on your system PATH. rasterio scans your
entire PATH for anything named `gdal*.dll` when it starts up, and if an older, incompatible GDAL
from QGIS/OSGeo4W gets found, Windows may load functions from that one instead of the matching
one installed in your conda environment – even though your environment itself is set up correctly.

**Step 1 – Confirm this is the cause**

With your environment active, run:
```powershell
where.exe gdal*.dll
```
If this lists more than one file – especially anything under `C:\OSGeo4W64\` or a QGIS install
folder, alongside the one under `...\anaconda3\envs\<your_env_name>\Library\bin\` – that's the
conflict.

**Step 2 – Strip the conflicting folder from PATH, but only within this environment**

This keeps QGIS/OSGeo4W working normally everywhere else on your system; it only changes what
this specific conda environment sees.

```powershell
mkdir "$env:CONDA_PREFIX\etc\conda\activate.d" -Force
@'
$env:Path = ($env:Path -split ';' | Where-Object { $_ -notlike '*OSGeo4W*' }) -join ';'
'@ | Out-File -FilePath "$env:CONDA_PREFIX\etc\conda\activate.d\strip_osgeo_path.ps1" -Encoding utf8
```

**Step 3 – Reactivate and relaunch**

```powershell
conda deactivate
conda activate <your_env_name>
where.exe gdal*.dll
```
This should now list only the `gdal.dll` inside your conda environment's own folder. Re-run
`voila FRC_voila.ipynb --show_tracebacks=True` – the import should now succeed.

> If you don't have QGIS/OSGeo4W installed but still see this error, run `where.exe gdal*.dll` anyway
> – the same conflict can come from another conda environment's `Library\bin` being on PATH. Adjust
> the `-notlike` filter above to match whatever folder shows up instead of `*OSGeo4W*`.

Then open `http://localhost:8866` in your browser. To stop the application, press `Ctrl+C` in the terminal.

---

## 🚀 First run

To check that everything works, follow the worked examples in [`FRC_manual.pdf`](https://raw.githubusercontent.com/elaziolkowska/Floral_resource_calculator/main/FRC_manual.pdf) with the example data shipped in `Data/Input_data`: **Section 3.1** (species level, with the example temperature record) or **Section 4.1** (habitat level). **Step 0** of the tool should show ✅ for all input files.

---

## 🖥️ Using the FRC Tool

The application is organised into six steps. Each step has a short instruction box and a status label; the step bar at the top shows what is still to be done. A comprehensive user manual with worked examples at every level is included in this repository as [`FRC_manual.pdf`](https://raw.githubusercontent.com/elaziolkowska/Floral_resource_calculator/main/FRC_manual.pdf). Brief step descriptions are also shown inline in the application.

### Step 0 – Environment setup
Confirms all required input files are found. If any item shows ❌, check that your data directory is complete.

### Step 1 – Phenology data source
Choose how flowering dates are determined:

- **Open-Meteo (auto-fetch)** – two-stage GDD model driven by daily temperature fetched automatically from Open-Meteo's ERA5-Land reanalysis (global coverage, ~0.1°, from 1950) – the same climate data source the phenology models were calibrated against. No file upload needed and works anywhere in the world. Drag the map marker or type coordinates directly (decimal degrees, e.g. 50.0 and 20.0; the defaults are latitude 50, longitude 20). Data source: Open-Meteo, CC BY 4.0.
- **Temperature CSV** – two-stage GDD model using site-specific daily temperatures (separator semicolon, comma or tab; columns: `Day`, `Month`, `Year`, `TempMean`, where `TempMean` is the daily mean temperature in °C). Example in `Input_data/test_phenology/`.
- **Observed phenology CSV** – measured dates used directly, bypassing the GDD model entirely; simulations restricted to plants in the file (separator semicolon, comma or tab; columns: `Plant`, `PlantNo`, `Year`, `Fstart_DOY`, `Fend_DOY`, `Fstartpeak_DOY`, `Fendpeak_DOY`). Example in `Input_data/test_phenology/`.

> **Peak-phase timing:** for the two GDD-modelled sources above (not Observed phenology CSV, which supplies real peak dates directly), when the peak phase starts and ends within the flowering window defaults to 27.5% / 72.5% of flowering length – calculated as the mean across Jachuła et al.'s field observations. This can be overridden per species via two **optional** columns in `FRC_phenology_input.csv`: `PEAK_START_FRACTION` and `PEAK_END_FRACTION`. Leave blank to use the default; fill in for a species where you have a better basis for its actual peak timing.

### Step 2 – Simulation years
Pre-filled with the year range covered by your phenology source. A changed range is used only after you click **Apply years**; **Return to default** restores the full range. DOY shift trend plots require at least 5 years.

### Step 3 – Level of analysis and phenology model quality
Select the spatial level and what to simulate:

- **Species** – pick one or more species from the list.
- **Habitat** – pick one or more of the 62 predefined habitats, or add your own with **Add new habitat?** (a composition CSV with columns `Plant`, `PlantNo`, `AverageCover`). An added habitat is available for the current session; **Save to habitat list** keeps it for later sessions (it is stored in `Data/Input_data`). **Edit composition** in the *Habitat composition* tab lets you change, remove or add species of a predefined habitat to test a scenario; the result is a separate “… (modified)” habitat and the original stays unchanged (manual, Sections 4.2–4.3). The habitat view has the tabs *Overview*, *Habitat composition* and *Phenology modelling details*; in *Habitat composition* the buttons **Rescale to original total**, **Reset to original** and **Use modified composition in this session** act on an edited composition (see the manual).
- **Landscape** – **Raster + description CSV** (a land-cover raster plus a CSV mapping each raster `Value` to a habitat code `Hab`; **you prepare this mapping yourself**, `Hab` must be a code from `habitats_list.csv`, and `-1` means no habitat) or **Precomputed CSV** (habitat areas and shares, no raster). Only the raster mode supports the animation and snapshot. Examples are in `Data/Input_data/test_landscape/`; the formats are in the table below and in the manual (Sections 1.6, 5.0–5.2).

At all levels, a **Phenology model quality filter** is available. Each species' onset and end stage each carry a reliability tier – reliable > low confidence > assumed default > poor fit (a fifth tier, "no valid fit", is kept only under *All species*) – and the filter options progressively exclude the weaker tiers:

- **All species** – include all simulatable species (default)
- **Poor fit excluded** – exclude species where either stage has a poor fit (negative cross-validated R²)
- **Assumed default excluded** – exclude species where either stage had too few observations for a real fit and fell back to a default base temperature (5 °C for onset, 10 °C for duration) with a directly computed threshold
- **Poor fit and assumed default excluded** – exclude both of the above; only reliable and low-confidence fits remain
- **Reliable only** – only species where both stages have a real, well-supported fit

The filter counts update dynamically to reflect only species present in the selected habitat(s). At **Habitat** and **Landscape** level, a live preview line ("N of M species will be used…") updates instantly as soon as you change the habitat selection or the filter dropdown – no confirmation step needed. At **Species** level, the same dropdown instead narrows which species appear in the pick-list below it, live as you change it; you still choose the exact species to simulate from that list yourself.

> **Filter logic:** a species is included only if **both** the onset and the duration stage meet the selected quality level. The filter limits which species are used in the calculation; it does not select species for you (at Species level it only narrows the pick-list).

### Step 4 – Resource distribution
Sets the **share of a plant's total seasonal production** allocated to each flowering phase – beginning, peak, end – directly implementing the *f* term of Equation 1 (Jachuła et al. 2021). Defaults: **15% / 70% / 15%** (a changed split is used only after **Apply distribution**; **Return to defaults** restores it). The End share is calculated automatically so that the three shares sum to 100%. Because each phase's share is spread evenly across that phase's own length (not a fixed rate multiplier), the split holds regardless of how long each phase actually turns out to be, and the daily curve sums to the full nominal total (production per floral unit × density) rather than only part of it.

### Step 5 – Run simulation
Optionally enter a **Save as** label (it is added to the names of all files saved in this run – CSVs, log file, plots and animation; if left empty, a timestamp is used instead), then click **▶ Run simulation**. Results appear in three tabs:

- **Plots** – the interactive plots (see below), each with a **💾 Save this plot (HTML)** button above it.
- **Simulation details** – the run messages, including the predicted flowering start and end DOY per plant and simulated year with the reliability label.
- **Downloads** – one CSV per resource (pollen, nectar, sugar) and file variant (totals vs. by-species/habitat breakdowns, depending on the level) and **💾 Save simulation as log file**, a plain-text record of the run. Hover over a button to see what the file contains.

Files are saved to `Data/Output_data`; an existing file is never overwritten. **↺ Reset all settings** returns the tool to its start state. See [`FRC_manual.pdf`](https://raw.githubusercontent.com/elaziolkowska/Floral_resource_calculator/main/FRC_manual.pdf) for the full description of every file.

---

## 📊 Output visualisations

| Plot type | Species | Habitat | Landscape |
|---|:---:|:---:|:---:|
| Daily production | ✓ | ✓ | ✓ |
| Daily shares | – | ✓ | ✓ |
| Pie contributions | – | ✓ | ✓ |
| Comparison / Production contributions | – | ✓ | ✓ |
| Flowering start DOY trend (OLS) | ✓ | – | – |
| Flowering end DOY trend (OLS) | ✓ | – | – |
| Spatio-temporal animation | – | – | ✓ |
| Landscape snapshot (single day) | – | – | ✓ |

Day-of-year labels such as “DOY 365 – Dec 30” follow a fixed calendar convention explained by the ⓘ next to the DOY controls and in the manual.

The plots in this table are interactive Plotly figures with hover text and a camera-icon toolbar button to save the view as a PNG in your browser's download folder. The **💾 Save this plot (HTML)** button above a plot saves it as an interactive HTML file in `Data/Output_data`, named with the *Save as* label or a timestamp. Nothing else is saved automatically except the animation. The **spatio-temporal animation** is the exception (see below).

The **spatio-temporal animation** and **landscape snapshot** (landscape level, raster input only – not available with a precomputed habitat-areas CSV) both show resource production across the landscape as a heatmap.

- **Animation**: click **Generate animation** to build daily frames across a chosen DOY range and step (Daily/Every 3 days/Weekly/Bi-weekly), then **🖼️ Display animation** to view them with Play/Pause and a scrub slider. Generating also auto-saves a self-contained `.gif` to the output folder, named with the *Save as* label (or a timestamp) – no separate save step needed. The interactive view has no hover tooltips (it's a plain image swapped per frame, not an interactive plot).
- **Landscape snapshot**: the same idea for exactly one day – click **Generate plot** for an immediate, interactive Plotly figure with hover text (habitat name + production value) and a camera-icon toolbar button to save it as a PNG. The **💾 Save this plot (HTML)** button saves it as an HTML file; no separate display step.

---

## 🗂️ Input Data Format Reference

| File | Separator | Required columns | Optional columns |
|---|---|---|---|
| `species_lookup.csv` | `,` | `PlantNo`, `SPECIES_NAME`, `genus`, `family` | `SUBSPECIES_ID`, `SUBSPECIES_NAME` – a subspecies or cultivar of the species in that row; the rows of one species share its `PlantNo`. Used only as additional names for matching by name. |
| `FRC_phenology_input.csv` | `,` | `PlantNo`, `Tbase_start`, `GDD_start`, `Tbase_duration`, `Tupper_duration`, `GDD_duration`, `RELIABILITY_start`, `RELIABILITY_end` | `PEAK_START_FRACTION`, `PEAK_END_FRACTION` – per-species override of the default 27.5%/72.5% peak-timing split (see Step 1 above). Leave blank to use the default. `RMSE_start_days`, `MAE_start_days`, `RMSE_end_days`, `MAE_end_days`, `n_used_start`, `n_used_end` – model-fit diagnostics shown in the phenology tables, not used in the calculation. |
| `production_per_floral_unit.csv` | `;` | `PlantNo`, `Plant`, `Pollen_ug`, `Nectar_ug`, `Sugar_ug` | – |
| `floral_unit_density.csv` | `;` | `PlantNo`, `Plant`, `Density` | – |
| `habitats_list.csv` | `;` | `Habitat_code`, `Habitat_name`, `RGB` | – |
| **Files you provide yourself** (the name of the file is not important, only its structure) | | | |
| Temperature CSV | `;`, `,` or tab | `Day`, `Month`, `Year`, `TempMean` | – |
| Phenology CSV | `;`, `,` or tab | `Plant`, `PlantNo`, `Year`, `Fstart_DOY`, `Fend_DOY`, `Fstartpeak_DOY`, `Fendpeak_DOY` | – |
| Habitat description CSV | `;`, `,` or tab | `Value`, `Hab`, `LE_name`, `RGB` | – (`Hab` = habitat code from `habitats_list.csv`, or `-1`) |
| Habitat plant composition CSV | `;`, `,` or tab | `Plant`, `PlantNo`, `AverageCover` | – |
| Precomputed landscape CSV | `;`, `,` or tab | `hab`, `count`, `area`, `share` | – |

The files you provide yourself (the five rows below the “Files you provide yourself” line) accept a semicolon, comma or tab as separator, detected automatically from the header line; column names must be spelled exactly as shown, numbers need a decimal point, and the file name does not matter. The tool's own data files (the first five rows) keep the separators shown and normally need no editing. `habitats_list.csv` needs only `Habitat_code`, `Habitat_name` and `RGB` (`RRR-GGG-BBB`). `RGB` is used only at landscape level, to display the habitat map with the correct colours if the habitat is used in a landscape later; otherwise it can be ignored.

**Species are matched by `PlantNo`.** In the phenology CSV and the habitat plant composition CSV, `PlantNo` is required and must be the identifier from `species_lookup.csv` (the same as in the production, density and phenology files). The tool uses `PlantNo` to find each species and shows it under its name in the FRC database, so differences in spelling do not matter. If `PlantNo` is empty or unknown, the tool tries the species name (ignoring case, extra spaces and listed synonyms) and reports what it did; leave `PlantNo` empty only for species that are not in the FRC database. Such species are listed as not simulated. A row whose name is a different species in the database than its `PlantNo` is skipped and reported, so that it can be corrected; and rows that refer to the same `PlantNo` are merged (covers summed).

---

## 🔧 Troubleshooting

> Both launch methods now run with `--show_tracebacks=True` by default, so if something breaks
> you'll see the actual Python error directly in the browser instead of the generic "There was
> an error when executing cell" message. Match what you see against the entries below.

**Docker: "virtualization support not detected" on startup** – see the detailed walkthrough
under *Option A – Docker → If you get "virtualization support not detected"* above.

**Docker: app doesn't load in browser but the container is running** – try
`http://127.0.0.1:8866` instead of `http://localhost:8866`; this is a known Docker
Desktop/Windows quirk unrelated to the app itself.

**Docker: port 8866 already in use** – change host port in `docker-compose.yml` (e.g. `"8867:8866"`) and open `http://127.0.0.1:8867`.

**Docker: “cannot connect to the Docker daemon” / `docker` not recognized** – Docker Desktop is not running yet, or PowerShell was opened before the installation finished; start Docker Desktop, wait for the steady whale icon, reopen PowerShell and try again.

**Docker: rebuild after code changes** – run `docker compose up --build`.

**Docker: where do I type the commands?** – in PowerShell/Terminal opened in the project folder (see 3a), not in Docker Desktop's *Builds* section; Docker Desktop just needs to be running.

**Step 0 shows ❌ for an input file** – the `Data/Input_data` folder is incomplete or was not unpacked fully; download the whole project again (see step 1) and do not move single files out of it.

**A habitat I added is gone after restarting** – added habitats are session-only unless you click **Save to habitat list**; saved habitats are stored in `Data/Input_data`, which `docker-compose.yml` mounts, so they survive restarts and rebuilds. If you use your own older `docker-compose.yml` without the `Input_data` line, add it (see 3a).

**“Missing '…' column. Found: […]” when processing a file** – a column name is misspelled or missing; compare with the Input Data Format Reference above and Section 1.6 of the manual.

**conda: Voilà does not open** – try `voila FRC_voila.ipynb --port=8867` or open `http://localhost:8867` manually.

**`rasterio` import error on Windows ("DLL load failed... specified procedure could not be found")** – see the
detailed walkthrough under *If you get a rasterio "DLL load failed" error* below.

**`ipyleaflet` map not rendering** – run `jupyter nbextension enable --py --sys-prefix ipyleaflet`.

**`ModuleNotFoundError` for any FRC module** – ensure Voilà is launched from the `notebooks/` directory.

**Landscape aggregation fails with "No share for habitats"** – habitat codes in the raster description CSV must exactly match those in `habitats_list.csv`.

**Animation is very slow or produces a large file** – use a coarser frame step (Every 3 days or Weekly) and/or narrow the DOY range. Rasters larger than 300×300 pixels are automatically downsampled.

**Kernel dies during simulation** – reduce year range or species selection; a very large combination of species × years can use significant memory.

---

## 📚 References

- [Voilà Documentation](https://voila.readthedocs.io/)
- [Jupyter Notebook Documentation](https://jupyter.org/documentation)
- [Anaconda User Guide](https://docs.anaconda.com/)
- [Open-Meteo Historical Weather API](https://open-meteo.com/)
- Filipiak, M., Walczyńska, A., Denisow, B., Petanidou, T. & Ziółkowska, E. (2022). Phenology and production of pollen, nectar, and sugar in 1612 plant species from various environments. *Ecology*, 103, e3705. [https://doi.org/10.1002/ecy.3705](https://doi.org/10.1002/ecy.3705)
- Jachuła, J., Denisow, B. & Wrzesień, M. (2021). Habitat heterogeneity helps to mitigate pollinator nectar sugar deficit and discontinuity in an agricultural landscape. *Science of the Total Environment*, 782, 146909. [https://doi.org/10.1016/j.scitotenv.2021.146909](https://doi.org/10.1016/j.scitotenv.2021.146909)
- Jachuła, J., Denisow, B., Wrzesień, M. & Ziółkowska, E. (2022). The need for weeds: Man-made, non-cropped habitats complement crops and natural habitats in providing honey bees and bumble bees with pollen resources. *Science of the Total Environment*, 840, 156551. [https://doi.org/10.1016/j.scitotenv.2022.156551](https://doi.org/10.1016/j.scitotenv.2022.156551)
- Ovaskainen, O., Meyke, E., Lo, C., Tikhonov, G., Delgado, M.d.M., Roslin, T. et al. (2020). Chronicles of nature calendar, a long-term and large-scale multitaxon database on phenology. *Scientific Data*, 7, 47. [https://doi.org/10.1038/s41597-020-0376-z](https://doi.org/10.1038/s41597-020-0376-z)

---

## 🏷️ Version and how to cite

**Version 1.1.0, 17 December 2026.** The input databases in this version cover 417 plant entries (415 distinct species); 200 of them can currently be simulated, and 62 predefined habitats are available. The input files in `Data/Input_data/` are derived from Supplementary Data S1 of the accompanying manuscript. In this version the pollen production of *Pinus sylvestris* was recalculated from stand-level production (9,495.9 µg per inflorescence), and the abundance of 23 trees and shrubs was derived from per-tree counts and crown projection area or from another basis (see Supplementary Information, Section S2).

Please cite both the tool and the accompanying manuscript:

- Ziółkowska, E. (2026). *Floral Resource Calculator (FRC Tool)*, version 1.1.0. Zenodo. [https://doi.org/10.5281/zenodo.22643445](https://doi.org/10.5281/zenodo.22643445). Citation metadata are in [`CITATION.cff`](CITATION.cff).
- Ziółkowska, E., Jachuła, J., Filipiak, Z., Walczyńska, A., Sowa, G., Mikołajczyk, Ł. & Filipiak, M. (2026). From plants to landscapes: a daily-resolution framework for modelling floral resource dynamics under land-use and climate change. Manuscript.

The databases are versioned and will be updated as new data become available; please state the version you used.

---

## 📖 How to Cite

If you use this tool, please cite:

> Ziółkowska, E. (2026). *Floral Resource Calculator (FRC) Tool* (v1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.22643445

[![DOI](https://zenodo.org/badge/1013040044.svg)](https://doi.org/10.5281/zenodo.22643445)

---

## 📄 License

This tool is released under the [MIT License](LICENSE) – see the `LICENSE` file for the full text.

The MIT license covers the *code*. Some bundled reference data have their own terms:

- Weather fetched via **Open-Meteo: Coordinates** (ERA5-Land reanalysis) is licensed **CC BY 4.0** by [Open-Meteo](https://open-meteo.com/) and is fetched live from their API, not redistributed here.
- Production per floral unit and floral unit density (`production_per_floral_unit.csv`, `floral_unit_density.csv` in `Data/Input_data/`) are based on literature records compiled by Filipiak et al. (2022), corrected and supplemented with other literature, unpublished data and expert knowledge. The source of every value, and every correction, is documented in Supplementary Data S1 of the accompanying manuscript. Equation 1 follows Jachuła et al. (2021). The flowering-phenology models (`FRC_phenology_input.csv`) are fitted to a database that integrates five sources: PEP725 (Pan European Phenology Project), the wild-plant phenology network of the Deutscher Wetterdienst (DWD), Ovaskainen et al. (2020), Filipiak et al. (2022) together with records from Jagiellonian University (UJ), and field observations by Jachuła et al. (2021, 2022); the sources and the modelling are described in the Supplementary Information (Section S3). Please cite these works if you reuse the data independently of the tool.

---

© 2026 – Floral Resource Calculator (FRC Tool)
