# Run guide

## Windows / VS Code

Open the extracted project directory (not the ZIP) using File → Open Folder. Put the three Kaggle CSVs in data/raw/. In the VS Code PowerShell terminal:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

If Python 3.12 is unavailable, use `py -3.11` or `python`. No PowerShell activation is needed for the commands above. Install the VS Code Python and Jupyter extensions, choose `.venv` as the kernel, then open each notebook in numbered order. Click Run All and save each notebook after execution. Notebook 01 uses `portfolio` by default; choose `quick` for low RAM, or `extended` for more ablations. If switching profile, rerun every notebook starting at 01; do not mix reports from separate profiles. Avoid running multiple training kernels at once; close earlier kernels when memory is tight.

The full portfolio uses all item–store series, 180 training days, and two 28-day holdouts. The feature arrays alone are roughly 1.15 GB on disk; LightGBM also allocates binning/training memory. Aim for 16 GB RAM for the portfolio profile (more is safer), several GB of free disk, and use a high-memory environment if necessary. Extended is heavier. Runtime depends on CPU, RAM and model convergence; no exact time is guaranteed.

To run without notebooks: `.\.venv\Scripts\python.exe run_all.py --profile portfolio`. This writes results, not saved notebook cell outputs.

## Colab (CPU; GPU is not required)

Upload the ZIP and three CSVs to your Google Drive in `MyDrive/m5_project/` (or upload into /content manually). In a notebook:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
import zipfile, shutil, os
from pathlib import Path
source = Path('/content/drive/MyDrive/m5_project')
with zipfile.ZipFile(source / 'retail-demand-forecasting.zip') as z:
    z.extractall('/content')
root = Path('/content/retail-demand-forecasting')
for filename in ['sales_train_validation.csv','calendar.csv','sell_prices.csv']:
    shutil.copy2(source/filename, root/'data'/'raw'/filename)
os.chdir(root)
```

```python
!python -m pip install -r requirements.txt
!python run_all.py --profile portfolio
```

If memory is insufficient, rerun with `--profile quick`. At the end, copy aggregate reports, README and (optionally) the local predictions/work/model artifacts to persistent storage before the Colab session ends. You can archive results for local use:

```python
from pathlib import Path
import zipfile
with zipfile.ZipFile('/content/retail_results.zip','w',zipfile.ZIP_DEFLATED) as z:
    z.write('README.md')
    for path in Path('reports').glob('*'):
        if path.is_file() and not path.name.startswith('predictions'):
            z.write(path)
shutil.copy2('/content/retail_results.zip',source/'retail_results.zip')
```

The CLI does not fill notebook outputs. To show notebook outputs, execute the notebooks in the environment where raw and intermediate files are available. Do not run notebook 04 again only to display metrics if already trained; use the provided saved-results display cell. Notebook 05 needs the prediction files and model artifacts (not included in the aggregate-only ZIP); run it before exporting reports from Colab.

## Publish

After a genuine run, inspect reports/business_summary.md, README.md, and charts. Ensure the profile shown is correct. Save notebook outputs. Check `git status --short --ignored` and `git ls-files -ci --exclude-standard` after staging. Exclude raw data, working arrays, model artifacts, virtual environment, secrets and predictions. Review data licence/rules before publishing exports. Publish only source code and permitted derived summary tables/figures. No source thesis PDF or personal details are included in this repository.
