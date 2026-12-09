# Caras lab fiber photometry pipeline

Python pipeline for fiber photometry recorded with TDT Synapse and behavior run in ePsych. It replaces the
[MATLAB pipeline](https://github.com/caraslab/caraslab-fiberphotometry) and its standalone behavior pipeline.

Two notebooks:

| Notebook | What it does |
|---|---|
| `Caraslab_FP_analysis_pipeline.ipynb` | **Preprocessing** (optional; aversive and appetitive AM): TDT tanks and ePsych files to dF/F, event timestamps and trial tables. **Analysis**: trial-aligned signals, z-scores, AUC, plots and summary files. The analysis also runs on output of the MATLAB pipeline. |
| `Behavior_pipeline.ipynb` | **Behavior only**, no photometry: ePsych files to one trial table per subject and day. |

## Install

1. Install [Miniconda](https://docs.anaconda.com/miniconda/). It installs Python too, so no separate Python is needed.
2. Clone this repository.
3. In a terminal (on Windows, the *Anaconda Prompt*), go to the repository folder, then create and activate an
   environment with Python 3.13:
   ```
   conda create -n caraslab_fp python=3.13
   conda activate caraslab_fp
   ```
4. Install the requirements with pip (some, such as `tdt`, are not on conda):
   ```
   pip install -r requirements.txt
   ```
5. Start Jupyter and open one of the notebooks:
   ```
   jupyter notebook
   ```
   In PyCharm, choose the `caraslab_fp` environment as the project interpreter instead.

## Photometry: `Caraslab_FP_analysis_pipeline.ipynb`

Run the cells in order. Each section says what to edit.

**Preprocessing** (`RUN_PREPROCESSING = True`) needs:

- `TANK_ROOT`: the folder holding the tank folders (`SUBJ-ID-####-yymmdd-hhmmss`).
- `BEHAVIOR_DIR`: the ePsych files, one folder per subject (`SUBJ-ID-####`).
- `OUTPUT_DIR`: a new project folder. It gets one folder per tank, plus `Data/` for the analysis.
  Do not use an old MATLAB project folder.

Folders left as `None`, and `TANK_IDS` or `BLOCKS` left as `[]`, are asked for in dialogs (tanks and blocks are
chosen from a list). The choices are printed, ready to paste into the settings next time. For recordings without
saved time ranges a window opens: click the start and end of each range to keep, then `Run`.

Every recording gets a metadata file (`Key files/<subject>_<block>_metadata.json`) with its subject, date,
paradigm, session type and files; the analysis finds recordings from these. Folders made by the MATLAB pipeline
have none, and there files are matched by name as before (see the folder structure in `Sample dataset`).

**dF/F differs from the MATLAB pipeline** (see `DFF_METHOD` in the notebook). Do not mix old and new dF/F in one
analysis.

**Analysis**: set `DATA_PATH` (or leave it to follow `OUTPUT_DIR`) and the analysis settings, then run the rest.

### Tanks on the lab server

Tanks can be read straight from the Synology server: each tank is read once, and everything after that works on
the local output. Use the UNC path (`\\server\share\...`) rather than a mapped drive letter, which some processes
do not see. Keep `OUTPUT_DIR` on a local drive. Do not process a tank that Synapse is still recording.

## Behavior only: `Behavior_pipeline.ipynb`

Set `EXPERIMENT_TYPE`, `BEHAVIOR_DIR` (one folder per subject) and `OUTPUT_DIR`; leave them as `None`, and
`SUBJECTS` as `[]`, to choose in dialogs. Output: `OUTPUT_DIR/<subfolder>/<subject>_<dd-Mon-yyyy>_trialInfo.csv`,
keeping each subject's ePsych subfolders (for example `4A_adaptiveDelay`).

- Subject and date are read from the ePsych files themselves, not their names.
- Sessions of one subject on the same day are joined into one table, with the trial index (appetitive
  `TrialIndex`, aversive `TrialID`) continuing.
- Trial onsets and offsets come from a recording's TTLs, so these tables do not have them.

## More

`MATLAB_port_plan.md` lists what was ported from MATLAB, what differs and how the output was checked against it.
