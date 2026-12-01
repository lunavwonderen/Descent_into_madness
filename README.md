# Descent into Madness

A Python project repository for our deep learning project: replicating and extending Oh et al. (2019), who used a deep neural network to identify depression in NHANES data.

## Getting started

Create and activate a virtual environment from the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then install the project's dependencies:

```powershell
pip install -r requirements.txt
```

## Repository contents

- `requirements.txt` lists the Python libraries the project needs, so everyone can install them with one command. When you start using a new library, add it to this file.
- `python_scripts/` holds the project's Python scripts, such as `make_rough_dataset.py`, which downloads NHANES 2005–2006 data and builds a rough dataset for prototyping the models.
- `.gitignore` excludes Python cache files, virtual environments, and the `data/` directory.
- `data/` is intended for local project data. Its contents are ignored by Git and will not be included in commits.

## Running the project

Run scripts from the repository root, so the `data/` folder is created in the right place. For example, to build the rough dataset:

```powershell
python python_scripts\make_rough_dataset.py
```

This saves the dataset to `data/processed/nhanes_2005_2006_rough.csv`.