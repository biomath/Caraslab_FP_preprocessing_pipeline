# Plan: port the MATLAB photometry preprocessing into this repo

Branch: `matlab-preprocessing-port` (from `main` at `30eddf6`). Port written (section 9). Not committed.

## 1. Scope

Photometry only, **aversive AM** and **appetitive AM** TDT Synapse recordings.
Raw tank + ePsych `.mat` files in; the files the Python analysis reads out.

### Ported

| MATLAB | Role |
|---|---|
| `caraslab_reformat_synapse_FP_data` | Tank to raw signals and session metadata |
| `caraslab_preprocess_FPdata` | Filter, time-range selection, baseline, 405 fit, dF/F, diagnostic plot |
| `doublefilter_FPdata`, `airPLS`, `IRLS_dFF` | Signal processing (see section 3) |
| `caraslab_select_epoc_events` | Event selection |
| `compile_FPdata_for_analyses` | Collect outputs into `Data/` |
| `caraslab_behav_pipeline` | Only the steps the two `_synapse` types need |
| `caraslab_combinefiles`, `listFiles`, `caraslab_lsdir` | Load ePsych sessions |
| `caraslab_appetitive_select_columns`, `decode_appetitive_respcode` | Appetitive trial columns |
| `caraslab_outputBehaviorTimestamps` | `aversiveAM_synapse` and `appetitiveAM_synapse` cases only |
| `detect_ePsych_drift` (Synapse branch), `estimate_appetitive_trial_ends`, `write_epoc_csv` | Timestamp helpers |

### Not ported

1IFC; Intan and all ephys; behavior-only modes; psychometric fitting (psignifit); opto and trial-block splitting; quick-look steps 5 to 7; every file the pipeline does not call.

### Behavioral data (decided)

Trial-count and d' files are left out. Everything needed to extract behavior is kept (columns and file names as MATLAB writes them):

- **Appetitive:** one `<subj>_<dd-Mon-yyyy>_trialInfo.csv` for every ePsych session with finished trials, **with or without a recording**, under `Data/Behavioral performance/<source subfolder>/` (for example `4A_adaptiveDelay`). Keep the source subfolder structure.
- **Appetitive and aversive:** per-recording `*_trialInfo.csv` in `Data/Key files/`; aversive also in `Data/Behavioral performance/` named by block.
- The combined `*_allSessions.mat` is not recreated.

Checked against the R script you shared: all columns it selects are present. One thing to note: it reads `Abort_AM` from the `Behavioral performance` files, and **none of the 25 appetitive files there has that column** (all 18 in `Key files` do), so the script fills it with 0. The port reproduces this unless you ask otherwise.

## 2. Layout

```
preprocessing/
  tank_io.py          read_block, raw signals, session metadata
  epocs.py            event selection
  signal_processing.py  filter, baseline, robust regression
  trange_selector.py  click-to-select time ranges
  dff.py              per-block processing and diagnostic plot
  epsych_io.py        load ePsych files
  timestamps/         aversive.py, appetitive.py, drift.py
  compile.py          collect into Data/
  run.py              driver
Caraslab_FP_analysis_pipeline.ipynb   preprocessing cells, then analysis
tests/                parity checks against MATLAB output
```

## 3. Signal processing

Rule: keep outputs identical to MATLAB, **except the baseline end weighting (below)**. Tested on one aversive and one appetitive recording, with the time ranges in `config.mat`. A direct translation reproduced the MATLAB `_dff.csv` (RMS difference 1e-5 and 2e-8 of the signal SD).

| Step | Candidate | dF/F difference (RMS, in SD) | Choice |
|---|---|---|---|
| 3 Hz filter | `scipy.signal.sosfiltfilt` | 0.004 and 0.0006; max 0.45 at a recording end | Not used: differs at ends |
| 3 Hz filter | MATLAB's forward-backward steps with `scipy.signal.lfilter` | reproduces MATLAB | **Use** |
| Baseline | `pybaselines` `airpls` | 0.10 and 0.70 | Not used |
| Baseline | `airPLS.py` from zmzhang/airPLS | 0.10 (r = 0.995) and 0.70 (r = 0.73) | Not used |
| Baseline | MATLAB airPLS on `scipy.linalg.solveh_banded` | reproduces MATLAB | **Use** |
| 405 fit | `statsmodels` `RLM`, `TukeyBiweight(c=1.4)` | 0.000002 and 0.00003; max 0.0014 on a third block | Not used: no leverage correction |
| 405 fit | direct translation of MATLAB `robustfit` | max 4e-15 on that third block (same inputs) | **Use** |

`airPLS.m` in the lab repo matches the upstream MATLAB file; the difference is between upstream's own versions. Parameters matched (lambda 1e8 = `10e7`, order 1, max 50 iterations; all 227 saved `config.mat` files that record them agree). `airPLS.py` has no `wep`/`p` arguments: it re-weights only the first and last sample, while `airPLS.m` re-weights the first and last 10% of the range (`wep=0.1`, `p=0.5`). Putting that rule into `airPLS.py` reproduces the MATLAB baseline (difference about 1e-8), and `airPLS.m` with `wep=0` reproduces `airPLS.py`. No lambda from 1e5 to 1e10 closes the gap. Its file header says LGPL-3 while the repository licence says BSD-3.

### End weighting off (decided)

`airpls` now defaults to `p=0`; MATLAB passed `p=0.5`. With 0.5, the baseline runs through the middle of the signal in the first and last 10% of each time range. Across 38 sessions (20 aversive project, including passive; 18 appetitive):

- 465 trough level, ends minus middle (median, SD): -1.06 with `p=0.5`, +0.02 with `p=0`.
- Correlation between the two dF/F traces: median 0.91, lowest 0.23.
- Slope of the 405 fit (median): 0.22 with `p=0.5`, -0.08 with `p=0`. To look into: whether the 405 subtraction helps.

Consequences: parity checks against MATLAB pass `p=0.5`. Production output uses the default, so **reprocess all sessions of both projects from the raw tanks and do not mix old and new dF/F** in one analysis.

## 4. Inputs

- Python `tdt` names the streams `_465A` / `_405A`. Use one internal name per channel; output columns stay `Ch465_mV`, `Ch405_mV`. Check the Rig 3 `415A` channel.
- Raw streams read with `tdt` match the MATLAB raw CSV to within its single-precision rounding (max 5e-5 mV).
- Epoc names matched on the two tanks read (aversive: `TTyp, RCod, Spou, Cam1, Opto`; appetitive: `PlT_, TrT_, SoT_, PeT_, TTT_, Cam1`).
- **ePsych files: use `mat-io` 1.0.2** (the files cannot be changed). It loaded all 96 appetitive and 479 aversive files and decoded `datetime` values; classdef objects such as `Info.Subject` come back as opaque objects with their properties. Still to check: field-by-field agreement with MATLAB's `trialInfo.csv` output. `pymatreader` and `mat73` document no support for these types.
- Skip stray files such as `test.mat`.

## 5. Python version

**Python 3.13** (3.13.17, the newest 3.13 with a Windows installer). Set up in `.venv` at the repo root, with versions pinned in `requirements.txt`.

To set up another computer:

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

- **Why not newer:** on 3.15, `h5py` (needed by `mat-io`) has no Windows package. On 3.14, `mat-io` 1.0.2 has no package and needs the Visual Studio C++ build tools. 3.13 needs no compiler.
- Checked on 3.13: no dependency conflicts; `mat-io` decoded all 575 ePsych files identically to 3.12; `tdt` reads match the MATLAB raw CSV; `airpls` dF/F matched MATLAB on 14 sessions; a Jupyter kernel runs.
- Existing analysis on the sample dataset: 19 CSV and 3 JSON outputs identical to those from the old versions (NumPy 1.26, pandas 2.1, Matplotlib 3.8). This needed an `if legend_handles:` guard on the two `fig.legend` calls in `helpers/plotting_and_measurements_helpers.py`, now applied (newer Matplotlib raises on an empty legend).
- Not covered: extinction / pump-triggered switches (off), running the LDA helpers (import only), PDF figures (not compared).

## 6. Phases

0. ~~Commit, push, branch.~~
1. ~~Environment and pinned requirements.~~
2. ~~Tank reading.~~
3. ~~ePsych reader.~~
4. ~~Signal processing and dF/F.~~
5. ~~Timestamps.~~
6. ~~Time-range selector, plots, compile, driver notebook.~~
7. ~~End to end through the existing analysis.~~

All done; results in section 9.

## 7. Output contract and validation

Keep names, columns and order:
- `Data/Whole session signal/<subj>_<block>_dff.csv`: `Time, Ch465_mV, Ch405_mV, Ch405_fit, Ch465_dff`
- `Data/Key files/`: `*_trialInfo.csv`, `*_spoutTimestamps.csv`, `*_platformTimestamps.csv`, `*_pelletTimestamps.csv`, and the trough, sound, camera and opto CSVs where MATLAB writes them; added: one `<subj>_<block>_metadata.json` per recording (section 9)

Run order, as in MATLAB: tank reading, behavior (needs the recording folders), dF/F, compile. Behavior must run before dF/F: the appetitive step writes rebuilt `Soun` and `RCod` events into session metadata, which later steps read. Old `config.mat` time ranges must be readable.

References: raw tanks in `temp_tank`, MATLAB output in `Photometry projects`. Add sessions with a trial-count mismatch, multiple time ranges and a passive recording; re-run MATLAB on them if their output predates the latest edits. Criteria: identical event counts, trial rows and outcomes; timestamps within 1e-6 s; dF/F within tolerance (computed with `p=0.5`).

## 8. Repository state

- This repo: `helpers/` and requirements committed and pushed to `main`. Notebooks left untracked.
- `caraslab-behavior-analysis`: committed and pushed to `batch_processing`.
- `caraslab-fiberphotometry`: committed and pushed to `biomath/caraslab-fiberphotometry` `main` (unarchived fork); the local `main` now tracks the `biomath` remote.

## 9. Result

Driver: the main notebook `Caraslab_FP_analysis_pipeline.ipynb`, whose optional preprocessing cells (`RUN_PREPROCESSING`) call `preprocessing/run.py`; the analysis `DATA_PATH` follows `OUTPUT_DIR`. The project notebooks (not the `_old` and `_debug` ones) have the same cells, off by default. Folders left `None` and an empty `TANK_IDS` are asked for in dialogs (`preprocessing/dialogs.py`), kept in front of the notebook window. Parity check: `python -m tests.check_against_matlab` (usage in the file).

Layout differences from section 2: `tables.py` added (CSV formatting); `helpers/recordings.py` added (analysis side, below). MATLAB's `<block>.info` is replaced by two JSON files, `<block>_metadata.json` and `<block>_epocs.json` (below); time ranges are kept in the metadata (no `config.json`). MATLAB's `<block>.mat`, `*_ePsychMetadata.mat`, `*_allSessions.mat` and `.fig` plots are not written.

### Recording metadata (replaces file-name matching)

Every recording gets a metadata file, filled in step by step (fields listed in `preprocessing/tank_io.py`, `METADATA_FIELDS`):
- tank step: subject, block, tank, paradigm (from `EXPERIMENT_TYPE`), session type, date, start time, duration, sampling rate, streams, number of events per TTL line, source tank block. The event arrays go to `<block>_epocs.json`, so the metadata stays small enough to read and edit.
- behavior step: the ePsych file matched and how (`behavior`), and every file written (`files`: `trial_info`, `spout_timestamps`, `platform_timestamps`, `trough_timestamps`, `sound_timestamps`, `pellet_timestamps`, `camera_timestamps`, `opto_timestamps`). A recording no longer matched on a re-run loses the entries of the earlier run (its old files stay on disk but are not used).
- dF/F step: `files.dff`, `files.plot`, and `dff`: time ranges, where they came from (given, saved, selected by hand, LED onset), airPLS settings, 405 fit. Saved time ranges are read back from here (then `config.json`, then MATLAB's `config.mat`).
- compile: a copy goes to `Data/Key files/<subject>_<block>_metadata.json`, its paths relative to that folder (so a moved `Data` folder still works), plus `block_folder`.

Session type comes from the block name, once: `PassivePre`, `PassivePost`, `Passive`, `Extinction`, `SpoutTraining` (`FP-spoutAM`), `Active` (aversive/appetitive/1IFC), else `Unknown` with a warning. A misnamed block is fixed by editing `session_type` in its metadata. On the 269 blocks of `temp_tank`, every name maps as intended, and the recording start date equals the block-name date in all 269.

Analysis (`helpers/recordings.py`): `find_recordings` reads the metadata files in `KEYS_PATH`; subject, date, paradigm, session type and files come from them (`EXPERIMENT_TYPE` and the path are no longer consulted for those). Trial types follow from paradigm and session type. Same-day grouping compares subject and date exactly (before: substrings of the path, so `SUBJ-ID-12` would also have taken `SUBJ-ID-1268`'s files). `recalculate_ePsych_responseLatency` and the camera-frame matcher take recordings, or still a list of file paths as the older notebooks pass them. Folders without metadata files (MATLAB output, the Sample dataset): each dF/F trace no metadata file lists is matched by file name with the earlier rules (`legacy_recording`); nothing is written there. Also fixed: a `SESSIONS_TO_EXCLUDE` given as one string filtered on `SESSIONS_TO_RUN` instead (a `TypeError` when that was `None`). Left as before: two recordings of one subject-day with the same trial type keep only the later one's trial table for that type (`trial_type_dict.update`).

Checked (December 2026): the analysis cells of the notebook, run with the code before this change and with this code on copies of the same `Data` folder, write the same files with the same content (CSV rows, session JSONs apart from the settings snapshot):
- With metadata files (this pipeline's output, `p=0`): 11 aversive subject-days covering a PassivePre/Active/PassivePost day, extinction, spout training, the 2024 `FP-Aversive` naming, a block with no dF/F and dF/F without a trial table (185 files); 12 appetitive blocks over 8 subject-days covering the old circuit without a sound TTL, no `RCod`, same-day pairs, no TTL lines and camera-only blocks (89 files).
- Without (file names): the Sample dataset (46 files, also with trialInfo paths passed to the latency recalculation as the older notebooks do), EGFP (29), LO (169), GCaMP6s (256), 4 MATLAB-era appetitive days of which 2 have no trial table (37), and 4 TH-GCaMP8m 1IFC sessions including the 9.89 Hz and 50.85 Hz ones (53).
- `tests/check_against_matlab.py` (SUBJ-ID-1193, SUBJ-ID-1289) and `tests/check_edge_cases.py` give the results below unchanged.

Checked against MATLAB (full test, December 2026): `tests/check_against_matlab.py` on every recording MATLAB processed in `temp_tank`, dF/F with `p=0.5`:
- 158 recordings (137 aversive in 7 tanks, 21 appetitive in 3 tanks), 1,362 checks. Events (`.info`), raw signals, timestamp files, trial tables and behavior files match.
- dF/F from the tank differs from MATLAB's by at most 9.2e-5 SD (aversive) and 7.9e-5 SD (appetitive). The cause is airPLS: its stiff linear solve rounds differently in MATLAB (`chol`) and SciPy (`solveh_banded`), and a sign flip of one residual changes its weights. dF/F computed from MATLAB's own raw file shows the same spread; the `robustfit` translation matches to 5e-14.
- Explained differences:
  - 5 recordings have one sample more or less at a time-range edge. MATLAB wrote `Time` with 7 significant digits and its saved ranges come from those rounded times, so the edge sample can fall on the other side. The check pairs the rows and notes this; the paired rows match.
  - SUBJ-ID-1189 `Behavior/shockTraining_active/SUBJ-ID-1189_FP-spoutAM-260603-101606_trialInfo.csv` is a stale MATLAB copy from before that session moved to `spoutAM_active`; the copy in `Info files` matches.
  - SUBJ-ID-1289 `FP-AppetitiveAM-261027-112128`: MATLAB never ran the behavior step on it (empty `Info files`); this run writes the files and a rebuilt `Soun`.
- Earlier: appetitive behavior files 24 of 25 byte-identical (the other differs only in column order); the 14-session signal test.

`tests/check_edge_cases.py` (copy of one block, tank unchanged): an interrupted recording (no end marker), channels of different length, and no TTL lines through the tank, both behavior steps, dF/F and the plot. Each runs with a warning instead of stopping.

Production runs on whole tanks (`p=0`; MATLAB's saved ranges reused, LED-onset detection elsewhere, no click window), then the combined notebook's analysis on the output:
- Appetitive, 3 tanks (SUBJ-ID-1281 preprocessed through the notebook with `RUN_PREPROCESSING`): 59 dF/F traces, 34 trial tables; the analysis wrote session JSONs and aligned signals for all 34 subject-days.
- Aversive, 9 tanks (13 minutes, 4 at a time): 194 recordings read, 170 dF/F traces, 149 trial tables, including SUBJ-ID-684 (2024, `FP-Aversive` block name). SUBJ-ID-1192 stopped before any work with the missing behavior folder named. The analysis (3.7 minutes) wrote session JSONs and aligned signals for 113 of the 119 subject-days with trial tables; the other 6 are `FP-spoutAM` training days, which the analysis does not take (no paradigm in the name).
- The only dF/F failures were recordings without saved ranges where no LED onset was found (aversive: 24, of which 19 under 2 minutes, the longest 10 minutes); none had MATLAB ranges. With `SELECT_TRANGES` on, the click window opens for these instead.
- Memory: 0.9 GB peak per 13-minute recording.

Intentional differences:
- `p=0` baseline (section 3).
- Aversive camera files: MATLAB's header line swallowed the first frame (4 format fields, 3 names). The Python files have a correct header and every frame, so frame indices from old files are off by one.
- A recording that matches ePsych sessions in several folders: appetitive takes the closest start time overall (MATLAB: last folder within 30 min).
- Sessions are ordered by start time, not file modification date.
- `Time` is double precision.

Fixed in review:
- Interrupted recordings: `tdt` sets no duration when the end marker is missing (length now taken from the signal); 465 and 405 channels of different length are cut to the shorter.
- Missing TTL lines: the tank step, both behavior steps and the plot warn and go on (dF/F is still computed); one failing recording no longer stops the behavior step of the others.
- `run.py` checks every path before doing anything (tanks, behavior folders, saved ranges) and rejects `TANK_IDS` given as one string.
- Time ranges: the selector refuses overlapping ranges and ranges under 2 samples; they are saved (now in the metadata) before the plot, so a plot error cannot lose ranges selected by hand.
- Memory: each dF/F plot stayed in memory (~0.6 GB, held by the figure's reference cycles) until Python's next garbage collection, so a run's memory swung between 2.4 and 6 GB per process; it is now freed after each plot.
- ePsych `datevec` seconds rounded to the microsecond in one shared function (the drift repair had its own copy).
- Notebook: rebuilt from the committed JSON with only the intended edits (the earlier save rewrote every cell); stops if the analysis `EXPERIMENT_TYPE` differs from the preprocessing one.
- Aversive recordings that no ePsych session names now get a warning (they were skipped without one, as in MATLAB).
- Older analysis bugs found by the full test:
  - `helpers/recalculate_ePsych_responseLatency.py` (on by default) crashed on AppetitiveAM sessions; it now skips them as it skips passive ones.
  - `helpers/extract_FP_trial_zscores.py`: a recording without a trial table, processed after one with, set `subj_date` and the session data to None for that subject-day, and the plots then crashed. Any day that mixes recordings with and without trial tables can hit it (MATLAB's own `Data` has one such day, SUBJ-ID-852 241212).

Not checked:
- The click window with a real mouse (clicks were simulated; the window itself opens from a Jupyter kernel).
- Rig 3 (`415A`), opto (`LEDt`), recovered crash files through to a recording.

Open:
- Same-day appetitive sessions are joined into one `<subj>_<date>_trialInfo.csv`, in order, with `TrialIndex` continuing (before: only the later one was kept, as in the MATLAB photometry pipeline). Also used by the standalone behavior pipeline (`behavior_pipeline/`, `Behavior_pipeline.ipynb`).
- Whether the 405 subtraction helps (section 3).
