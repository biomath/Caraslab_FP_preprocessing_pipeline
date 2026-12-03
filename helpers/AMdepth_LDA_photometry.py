"""
AMdepth_LDA_photometry.py

LDA-based AMdepth classifier for fiber photometry (GCaMP z-scored) data.
Decodes AM depth (3–7 ordinal categories) from the Calcium_zscore time series.
Designed to be called from inside a processing pipeline.

Usage
-----
    from AMdepth_LDA_photometry import AMdepth_LDA_photometry

    analysis_id = ['0-3s_window']
    json_filenames = glob(SETTINGS_DICT['OUTPUT_PATH'] + sep + 'JSON files' + sep + '*json')
    AMdepth_LDA_photometry(json_filenames, SETTINGS_DICT['OUTPUT_PATH'], analysis_id)

JSON structure expected
-----------------------
    {
      "Subject": "SUBJ-ID-XXXX",
      "Date":    "YYMMDD",
      "AnalysisID": {
        "<id>": {
          "Alignment": {
            "trial_aligned": {            # or "response_aligned"
              "Trial type": {
                "Hit (all)": {
                    "Calcium_zscore": [[...], ...],
                    "AMdepth": [...],
                    "Time_s": [...],
                    ...
                },
                ...
              }
            }
          }
        }
      }
    }

CV strategy
-----------
Primary  : Leave-one-session-out (LOSO) across the pooled dataset, and separately
           within early / late training subsets.
Secondary: Within-session stratified k-fold (written to CSV; treat as exploratory).
"""

import json
import csv
from os.path import sep

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, patches
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

import warnings
warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
# COLOURS
# ──────────────────────────────────────────────────────────────────────────────
_COLOR_EARLY = "#C1666B"
_COLOR_LATE  = "#4281A4"
_COLOR_MID   = "#D4B483"
_COLOR_SHUF  = "#AAAAAA"
_STAGE_COLORS = {"early": _COLOR_EARLY, "late": _COLOR_LATE, "mid": _COLOR_MID}


# ──────────────────────────────────────────────────────────────────────────────
# INTERNAL HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _get_analysis_block(d, preferred_analysis_id=None):
    """Return the chosen AnalysisID sub-dict (first key if preference not found)."""
    ids = list(d["AnalysisID"].keys())
    chosen = (preferred_analysis_id
              if preferred_analysis_id is not None and preferred_analysis_id in ids
              else ids[0])
    return d["AnalysisID"][chosen]


def _get_signal_matrix(trial_type_block, signal_field, time_s_raw, time_window):
    """
    Extract (n_trials, n_timepoints) from a trial-type block, trimmed to time_window.

    Returns
    -------
    X : np.ndarray (n_trials, n_kept_tp)
    t : np.ndarray (n_kept_tp,)
    """
    X = np.array(trial_type_block[signal_field], dtype=float)
    t = np.array(time_s_raw, dtype=float)
    if time_window is not None:
        mask = (t >= time_window[0]) & (t <= time_window[1])
        X, t = X[:, mask], t[mask]
    return X, t


def _preprocess_session_amdepth(path, alignment, signal_field, amdepth_field,
                                 trial_types_to_include, time_window,
                                 min_trials_per_class, preferred_analysis_id):
    """
    Load one *_sessionData.json and return feature matrix + AMdepth integer labels.

    Trials are pooled from every entry in trial_types_to_include that is present
    in the JSON.  The AMdepth value for each trial becomes its class label (encoded
    as 0, 1, 2, … in sorted order of unique depth values).  Classes with fewer than
    min_trials_per_class trials are silently dropped rather than causing the whole
    session to be skipped.

    Returns (X, y, time_s, subject, date) or (None, ...) on failure.
    """
    with open(path, "r") as f:
        d = json.load(f)

    subject = d.get("Subject", "unknown")
    date    = str(d.get("Date", "unknown"))

    try:
        analysis    = _get_analysis_block(d, preferred_analysis_id)
        trial_types = analysis["Alignment"][alignment]["Trial type"]
    except KeyError as e:
        print(f"  [{subject}_{date}] Missing key {e} — skipping")
        return None, None, None, None, None

    # ── Pool trials from all requested trial-type blocks ─────────────────────
    X_parts, depth_parts, time_s_raw = [], [], None

    for tt_key in trial_types_to_include:
        if tt_key not in trial_types:
            continue
        tt_block = trial_types[tt_key]

        if time_s_raw is None:
            try:
                time_s_raw = tt_block["Time_s"]
            except KeyError:
                print(f"  [{subject}_{date}] 'Time_s' not found in {tt_key!r} — skipping block")
                continue

        try:
            X_tt, t = _get_signal_matrix(tt_block, signal_field, time_s_raw, time_window)
        except KeyError:
            print(f"  [{subject}_{date}] Signal field {signal_field!r} not in {tt_key!r} — skipping block")
            continue

        depths = tt_block.get(amdepth_field)
        if depths is None:
            print(f"  [{subject}_{date}] {amdepth_field!r} not in {tt_key!r} — skipping block")
            continue

        depths = np.array(depths, dtype=float)
        if len(depths) != X_tt.shape[0]:
            print(f"  [{subject}_{date}] AMdepth length mismatch in {tt_key!r} — skipping block")
            continue

        X_parts.append(X_tt)
        depth_parts.append(depths)

    if not X_parts:
        print(f"  [{subject}_{date}] No usable trial-type blocks — skipping")
        return None, None, None, None, None

    X      = np.concatenate(X_parts, axis=0)
    depths = np.concatenate(depth_parts)

    # ── Encode AMdepth as integer labels ──────────────────────────────────────
    valid_depth = ~np.isnan(depths)
    X, depths   = X[valid_depth], depths[valid_depth]

    unique_depths  = np.sort(np.unique(depths))
    depth_to_label = {float(d): i for i, d in enumerate(unique_depths)}
    y = np.array([depth_to_label[float(dep)] for dep in depths], dtype=int)

    # Drop sparse classes rather than discarding the whole session
    kept_labels = [c for c in range(len(unique_depths))
                   if np.sum(y == c) >= min_trials_per_class]
    if len(kept_labels) < 2:
        print(f"  [{subject}_{date}] Fewer than 2 AMdepth classes have "
              f">={min_trials_per_class} trials — skipping")
        return None, None, None, None, None

    if len(kept_labels) < len(unique_depths):
        dropped = [unique_depths[c] for c in range(len(unique_depths)) if c not in kept_labels]
        print(f"  [{subject}_{date}] Dropping sparse AMdepth classes: {dropped}")
        mask    = np.isin(y, kept_labels)
        X, y    = X[mask], y[mask]
        remap   = {old: new for new, old in enumerate(kept_labels)}
        y       = np.array([remap[c] for c in y], dtype=int)
        unique_depths = unique_depths[kept_labels]

    # ── Remove time points that are NaN in any trial ─────────────────────────
    valid_tp = ~np.isnan(X).any(axis=0)
    X, t     = X[:, valid_tp], t[valid_tp]

    if X.shape[1] == 0:
        print(f"  [{subject}_{date}] All time points are NaN — skipping")
        return None, None, None, None, None

    return X, y, t, subject, date


# ──────────────────────────────────────────────────────────────────────────────
# CLASSIFICATION HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _fit_lda_fold(X_train, y_train, X_test, y_test, rng,
                   lda_solver, lda_shrinkage):
    """One train/test split: LDA + label-shuffled control. Returns (bac, bac_shuf)."""
    sc   = StandardScaler()
    X_tr = sc.fit_transform(X_train)
    X_te = sc.transform(X_test)

    y_shuf   = rng.permutation(y_train)
    lda      = LinearDiscriminantAnalysis(solver=lda_solver, shrinkage=lda_shrinkage)
    lda_shuf = LinearDiscriminantAnalysis(solver=lda_solver, shrinkage=lda_shrinkage)

    lda.fit(X_tr, y_train)
    lda_shuf.fit(X_tr, y_shuf)

    return (balanced_accuracy_score(y_test, lda.predict(X_te)),
            balanced_accuracy_score(y_test, lda_shuf.predict(X_te)))


def _classify_loso(X_list, y_list, session_ids, rng, lda_solver, lda_shrinkage):
    """
    Leave-one-session-out CV.

    Returns (mean_bac, mean_shuf, per_fold)
    where per_fold is a list of (session_id, bac, bac_shuf).
    """
    if len(X_list) < 2:
        print("  LOSO needs ≥2 sessions — skipping")
        return np.nan, np.nan, []

    # Align time dimension across sessions (truncate to shortest)
    min_len = min(x.shape[1] for x in X_list)
    X_pool  = np.concatenate([x[:, :min_len] for x in X_list], axis=0)
    y_pool  = np.concatenate(y_list)
    groups  = np.concatenate([np.full(len(y), i) for i, y in enumerate(y_list)])

    fold_bac, fold_shuf, per_fold = [], [], []
    for tr_idx, te_idx in LeaveOneGroupOut().split(X_pool, y_pool, groups):
        y_te = y_pool[te_idx]
        if len(np.unique(y_te)) < 2:
            continue   # can't score a single-class test fold
        bac, shuf = _fit_lda_fold(
            X_pool[tr_idx], y_pool[tr_idx],
            X_pool[te_idx], y_te,
            rng, lda_solver, lda_shrinkage,
        )
        fold_bac.append(bac); fold_shuf.append(shuf)
        per_fold.append((session_ids[np.unique(groups[te_idx])[0]], bac, shuf))

    if not fold_bac:
        return np.nan, np.nan, []
    return float(np.nanmean(fold_bac)), float(np.nanmean(fold_shuf)), per_fold


def _classify_within_session(X, y, n_folds, rng, lda_solver, lda_shrinkage, random_seed):
    """Stratified k-fold within one session. Returns (mean_bac, mean_shuf)."""
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    fold_bac, fold_shuf = [], []
    try:
        for tr_idx, te_idx in cv.split(X, y):
            bac, shuf = _fit_lda_fold(
                X[tr_idx], y[tr_idx], X[te_idx], y[te_idx],
                rng, lda_solver, lda_shrinkage,
            )
            fold_bac.append(bac); fold_shuf.append(shuf)
    except ValueError:
        return np.nan, np.nan
    return float(np.nanmean(fold_bac)), float(np.nanmean(fold_shuf))


# ──────────────────────────────────────────────────────────────────────────────
# PLOTTING HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _bar_with_scatter(ax, groups_dict, title, random_seed, chance=50.0):
    """
    Grouped bar chart (actual vs. shuffled) with individual session dots + SEM.

    Parameters
    ----------
    groups_dict : dict  {group_label: {"actual": [pct, ...], "shuffled": [pct, ...]}}
    """
    labels = list(groups_dict.keys())
    x      = np.arange(len(labels))
    width  = 0.35
    rng    = np.random.default_rng(random_seed)

    for i, label in enumerate(labels):
        vals_act  = np.array(groups_dict[label]["actual"],   dtype=float)
        vals_shuf = np.array(groups_dict[label]["shuffled"], dtype=float)
        color = _STAGE_COLORS.get(label.lower().split()[0], _COLOR_MID)

        for pos, vals, c, a in [
            (i - width / 2, vals_act,  color,     0.85),
            (i + width / 2, vals_shuf, _COLOR_SHUF, 0.65),
        ]:
            ax.bar(pos, np.nanmean(vals), width, color=c, alpha=a, zorder=2)
            if np.sum(~np.isnan(vals)) > 1:
                se = np.nanstd(vals) / np.sqrt(np.sum(~np.isnan(vals)))
                ax.errorbar(pos, np.nanmean(vals), yerr=se,
                            fmt="none", color="black", capsize=3, zorder=4)
            jitter = rng.uniform(-0.06, 0.06, size=len(vals))
            ax.scatter(pos + jitter, vals, s=25, color="black",
                       alpha=0.7, zorder=5, linewidths=0)

    ax.axhline(chance, linestyle="--", color="gray", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Balanced accuracy (%)"); ax.set_title(title, fontsize=10)
    ax.set_ylim([0, 105])
    ax.spines[["top", "right"]].set_visible(False)


def _plot_per_session_bars(ax, within_results, title, random_seed, chance=50.0):
    """One bar-pair (actual / shuffled) per session, coloured by training stage."""
    keys  = sorted(within_results.keys())
    x     = np.arange(len(keys))
    width = 0.35

    for i, k in enumerate(keys):
        color = _STAGE_COLORS.get(within_results[k]["stage"], _COLOR_MID)
        ax.bar(i - width / 2, within_results[k]["bac"]  * 100, width,
               color=color, alpha=0.85, zorder=2)
        ax.bar(i + width / 2, within_results[k]["shuf"] * 100, width,
               color=_COLOR_SHUF, alpha=0.65, zorder=2)

    ax.axhline(chance, linestyle="--", color="gray", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Balanced accuracy (%)"); ax.set_title(title, fontsize=10)
    ax.set_ylim([0, 105])
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[
        patches.Patch(facecolor=_COLOR_EARLY, label="Early"),
        patches.Patch(facecolor=_COLOR_LATE,  label="Late"),
        patches.Patch(facecolor=_COLOR_MID,   label="Mid"),
        patches.Patch(facecolor=_COLOR_SHUF,  label="Shuffled"),
    ], frameon=False, fontsize=7)



# ──────────────────────────────────────────────────────────────────────────────
# TIME-RESOLVED CLASSIFICATION HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _build_cumulative_auc(X, t):
    """
    Convert a (n_trials, n_timepoints) signal matrix into a cumulative AUC
    matrix of the same shape.

    At each time index i, the feature value is the trapezoidal integral of the
    signal from t[0] to t[i].  This gives a monotonically accumulating scalar
    per trial that captures how much total response has built up by time T,
    and is far more stable than a single 40 ms sample.

    Returns
    -------
    X_auc : np.ndarray (n_trials, n_timepoints)
    """
    dt = np.diff(t, prepend=t[0])          # sample intervals; first interval = 0
    X_auc = np.cumsum(X * dt[np.newaxis, :], axis=1)
    return X_auc


def _build_windowed_auc(X, t, window_s):
    """
    Convert a (n_trials, n_timepoints) signal matrix into a windowed AUC
    matrix of the same shape.

    At each time index i, the feature value is the trapezoidal integral of the
    signal within a symmetric window of width window_s centered on t[i].
    Unlike cumulative AUC, this captures local response amplitude at each
    moment without dilution from integrating the flat pre-response baseline.

    Parameters
    ----------
    X        : np.ndarray (n_trials, n_timepoints)
    t        : np.ndarray (n_timepoints,)
    window_s : float  half-width of the window in seconds

    Returns
    -------
    X_wauc : np.ndarray (n_trials, n_timepoints)
    """
    n_tp   = len(t)
    dt     = np.diff(t, prepend=t[0])
    X_wauc = np.full_like(X, np.nan)

    for i in range(n_tp):
        mask = (t >= t[i] - window_s / 2) & (t <= t[i] + window_s / 2)
        if mask.sum() < 2:
            X_wauc[:, i] = X[:, i]   # fallback: single sample
        else:
            X_wauc[:, i] = np.trapz(X[:, mask], t[mask], axis=1)

    return X_wauc


def _classify_timecourse_within(X_auc, y, t, n_folds, rng,
                                 lda_solver, lda_shrinkage, random_seed):
    """
    Per-time-point LDA with stratified k-fold within a single session.

    At each time point the feature is the single cumulative-AUC scalar for
    that trial.  Returns accuracy and shuffled-accuracy arrays over time.

    Returns
    -------
    acc      : np.ndarray (n_timepoints,)
    acc_shuf : np.ndarray (n_timepoints,)
    """
    n_tp  = X_auc.shape[1]
    acc      = np.full(n_tp, np.nan)
    acc_shuf = np.full(n_tp, np.nan)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)

    for tp in range(n_tp):
        x_tp = X_auc[:, tp].reshape(-1, 1)   # (n_trials, 1)
        fold_bac, fold_shuf = [], []
        try:
            for tr_idx, te_idx in cv.split(x_tp, y):
                bac, shuf = _fit_lda_fold(
                    x_tp[tr_idx], y[tr_idx],
                    x_tp[te_idx], y[te_idx],
                    rng, lda_solver, lda_shrinkage,
                )
                fold_bac.append(bac); fold_shuf.append(shuf)
        except ValueError:
            continue
        if fold_bac:
            acc[tp]      = float(np.nanmean(fold_bac))
            acc_shuf[tp] = float(np.nanmean(fold_shuf))

    return acc, acc_shuf


def _classify_timecourse_loso(X_auc_list, y_list, t, session_ids, rng,
                               lda_solver, lda_shrinkage):
    """
    Per-time-point LDA with LOSO across a collection of sessions.

    Returns
    -------
    acc_per_fold  : np.ndarray (n_sessions, n_timepoints)  — actual BAC
    shuf_per_fold : np.ndarray (n_sessions, n_timepoints)  — shuffled BAC
    valid_ids     : list of str — session IDs in the same row order
    """
    if len(X_auc_list) < 2:
        return np.array([]), np.array([]), []

    # Align time dimension (truncate to shortest)
    min_len   = min(x.shape[1] for x in X_auc_list)
    X_pool    = np.concatenate([x[:, :min_len] for x in X_auc_list], axis=0)
    y_pool    = np.concatenate(y_list)
    groups    = np.concatenate([np.full(len(y), i) for i, y in enumerate(y_list)])
    n_tp      = min_len
    n_sess    = len(X_auc_list)

    acc_per_fold  = np.full((n_sess, n_tp), np.nan)
    shuf_per_fold = np.full((n_sess, n_tp), np.nan)
    valid_ids     = []
    fold_idx      = 0

    for tr_idx, te_idx in LeaveOneGroupOut().split(X_pool, y_pool, groups):
        y_te = y_pool[te_idx]
        if len(np.unique(y_te)) < 2:
            fold_idx += 1
            continue

        held_out = session_ids[np.unique(groups[te_idx])[0]]
        valid_ids.append(held_out)

        for tp in range(n_tp):
            x_tr = X_pool[tr_idx, tp].reshape(-1, 1)
            x_te = X_pool[te_idx, tp].reshape(-1, 1)
            try:
                bac, shuf = _fit_lda_fold(
                    x_tr, y_pool[tr_idx],
                    x_te, y_te,
                    rng, lda_solver, lda_shrinkage,
                )
                acc_per_fold[fold_idx, tp]  = bac
                shuf_per_fold[fold_idx, tp] = shuf
            except Exception:
                pass

        fold_idx += 1

    # Trim to used folds
    acc_per_fold  = acc_per_fold[:len(valid_ids), :n_tp]
    shuf_per_fold = shuf_per_fold[:len(valid_ids), :n_tp]

    return acc_per_fold, shuf_per_fold, valid_ids


def _plot_timecourse(ax, t, mean_acc, sem_acc, mean_shuf, sem_shuf,
                     color, label, chance=50.0):
    """Plot a decoding accuracy timecourse with SEM ribbon and shuffled baseline."""
    ax.fill_between(t, (mean_acc - sem_acc) * 100, (mean_acc + sem_acc) * 100,
                    alpha=0.25, color=color)
    ax.plot(t, mean_acc * 100, color=color, linewidth=1.5, label=label)
    ax.fill_between(t, (mean_shuf - sem_shuf) * 100, (mean_shuf + sem_shuf) * 100,
                    alpha=0.15, color="gray")
    ax.plot(t, mean_shuf * 100, color="gray", linewidth=1.0,
            linestyle="--", label=f"{label} (shuffled)")
    ax.axhline(chance, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Balanced accuracy (%)")
    ax.spines[["top", "right"]].set_visible(False)

# ──────────────────────────────────────────────────────────────────────────────
# PUBLIC FUNCTION
# ──────────────────────────────────────────────────────────────────────────────

def AMdepth_LDA_photometry(
    json_filenames,
    output_path,
    analysis_id,
    # ── Data selection ────────────────────────────────────────────────────────
    alignment              = "trial_aligned",   # "trial_aligned" | "response_aligned"
    signal_field           = "Calcium_zscore",
    amdepth_field          = "AMdepth",
    trial_types_to_include = ("Hit (all)",),    # pool trials from these trial-type keys
    preferred_analysis_id  = None,              # which AnalysisID block to use; None → first
    time_window            = [0, 2],            # [start_s, end_s] or None for full window
    subjects_to_run        = None,              # list of subject strings, or None for all
    # ── Training stage labels ─────────────────────────────────────────────────
    threshold_csv          = None,              # path to CSV with Subject, Session, Day
    early_days             = (1,),
    late_days              = (8, 9, 10),
    # ── Classification settings ───────────────────────────────────────────────
    min_trials_per_class   = 3,
    lda_solver             = "lsqr",
    lda_shrinkage          = "auto",            # Ledoit-Wolf; handles n_features >> n_samples
    n_folds                = 5,                 # for within-session k-fold
    random_seed            = 0,
    cv_method              = 'loso',          # 'loso' | 'within_session' | 'both'
    decoder                = 'scalar',         # 'scalar' | 'timecourse' | 'both'
    timecourse_feature     = 'windowed_auc',  # 'cumulative_auc' | 'windowed_auc'
    timecourse_window_s    = 0.5,             # window width in seconds for windowed_auc
):
    """
    Decode AM depth from photometry z-score time series using multiclass LDA.

    Parameters
    ----------
    json_filenames : list of str
        Paths to *_sessionData.json files (e.g. from glob).
    output_path : str
        Directory where PDF and CSV outputs will be written.
    analysis_id : list of str or str
        Label(s) appended to output filenames. If a list, the first element is used.
    alignment : str
        Alignment block to decode: "trial_aligned" or "response_aligned".
    signal_field : str
        Key inside each trial-type block containing the z-scored time series.
    amdepth_field : str
        Key inside each trial-type block containing the per-trial AM depth values.
    trial_types_to_include : sequence of str
        Trial-type keys to pool when building the feature matrix.
        Trials across all listed keys are concatenated; their AMdepth values
        become the class labels.
    preferred_analysis_id : str or None
        Specific AnalysisID key to use from the JSON. None → first key.
    time_window : [float, float] or None
        Time range in seconds to use as features. None → full stored window.
    subjects_to_run : list of str or None
        Subset of subjects to include. None → all files in json_filenames.
    threshold_csv : str or None
        Path to CSV with columns Subject, Session, Day. Required for early/late
        stage labelling. If None, all sessions are labelled 'mid'.
    early_days : tuple of int
        Day numbers classified as early training.
    late_days : tuple of int
        Day numbers classified as late training.
    min_trials_per_class : int
        Minimum trials per AMdepth class to retain that class. Classes below
        this threshold are dropped; sessions with fewer than 2 remaining classes
        are skipped entirely.
    lda_solver : str
        LDA solver passed to LinearDiscriminantAnalysis.
    lda_shrinkage : str or float
        Shrinkage parameter. 'auto' uses Ledoit-Wolf estimation.
    n_folds : int
        Number of folds for within-session stratified k-fold CV.
    random_seed : int
        Random seed for reproducibility.
    cv_method : str
        Which cross-validation strategy to run.
        'loso'           : leave-one-session-out only (default).
        'within_session' : per-session stratified k-fold only.
        'both'           : run both and write all results to CSV/PDF.
    decoder : str
        Which decoder output to produce.
        'scalar'     : single BAC per session (default, current behaviour).
        'timecourse' : cumulative-AUC LDA at each time point.
        'both'       : run scalar and timecourse decoders.
    """

    # ── Normalise analysis_id to a string tag ─────────────────────────────────
    if isinstance(analysis_id, (list, tuple)):
        run_tag = str(analysis_id[0])
    else:
        run_tag = str(analysis_id)

    file_tag = f"AMdepth_LDA_{run_tag}_{alignment}"
    rng      = np.random.default_rng(random_seed)

    tt_label = "+".join(trial_types_to_include)

    # ── Training stage lookup ─────────────────────────────────────────────────
    stage_lookup = {}
    if threshold_csv is not None:
        # Support both comma- and tab-separated threshold files
        tdf = pd.read_csv(threshold_csv, sep=None, engine="python")
        for _, row in tdf.iterrows():
            date_part = str(row["Session"]).split("-")[0]
            key       = f"{row['Subject']}_{date_part}"
            day       = int(row["Day"])
            stage_lookup[key] = (
                "early" if day in early_days else
                "late"  if day in late_days  else
                "mid"
            )
    else:
        print("  [Warning] No threshold_csv provided — all sessions labelled 'mid'")

    # ── Filter by subject ─────────────────────────────────────────────────────
    if subjects_to_run is not None:
        json_filenames = [p for p in json_filenames
                          if any(s in p for s in subjects_to_run)]

    print(f"\n{'─' * 60}")
    print(f"AMdepth_LDA_photometry | run_tag={run_tag!r} | {len(json_filenames)} file(s)")
    print(f"  alignment={alignment!r} | signal={signal_field!r} | window={time_window}")
    print(f"  trial types: {list(trial_types_to_include)}")
    print(f"{'─' * 60}")

    # ── Preprocess ────────────────────────────────────────────────────────────
    print("\nPreprocessing sessions...")
    session_data = {}

    for path in sorted(json_filenames):
        X, y, time_s, subject, date = _preprocess_session_amdepth(
            path, alignment, signal_field, amdepth_field,
            trial_types_to_include, time_window,
            min_trials_per_class, preferred_analysis_id,
        )
        if X is None:
            continue

        key      = f"{subject}_{date}"
        stage    = stage_lookup.get(key, "mid")
        n_cls    = len(np.unique(y))
        cls_counts = " / ".join(str(int(np.sum(y == c))) for c in range(n_cls))
        session_data[key] = {"X": X, "y": y, "time_s": time_s,
                             "stage": stage, "n_classes": n_cls}
        print(f"  {key}: {X.shape[0]} trials ({n_cls} classes: {cls_counts}) | "
              f"{X.shape[1]} features | stage={stage}")

    n_sessions = len(session_data)
    print(f"\n  {n_sessions} session(s) ready for classification")

    if n_sessions == 0:
        print("  Nothing to classify — check json_filenames and trial-type keys.")
        return

    # Chance level = 1 / n_classes (use median n_classes across sessions for display)
    all_n_classes = [v["n_classes"] for v in session_data.values()]
    modal_n_classes = int(np.median(all_n_classes))
    chance_pct = 100.0 / modal_n_classes
    print(f"  Chance level: {chance_pct:.1f}% (median n_classes={modal_n_classes})")

    # Convenience lists preserving insertion order
    sd_keys = list(session_data.keys())
    X_list  = [session_data[k]["X"] for k in sd_keys]
    y_list  = [session_data[k]["y"] for k in sd_keys]

    run_loso   = cv_method in ('loso', 'both')
    run_within = cv_method in ('within_session', 'both')

    # ── LOSO ─────────────────────────────────────────────────────────────────
    folds_all, folds_early, folds_late = [], [], []
    bac_all = shuf_all = bac_early = shuf_early = bac_late = shuf_late = np.nan

    if run_loso:
        print("\n[LOSO] All sessions")
        bac_all, shuf_all, folds_all = _classify_loso(
            X_list, y_list, sd_keys, rng, lda_solver, lda_shrinkage,
        )
        print(f"  BAC={bac_all * 100:.1f}%   shuffled={shuf_all * 100:.1f}%")

        def _loso_subset(stage_label):
            sub = [k for k in sd_keys if session_data[k]["stage"] == stage_label]
            print(f"\n[LOSO] {stage_label.capitalize()} training ({len(sub)} sessions)")
            if len(sub) < 2:
                print("  Not enough sessions for LOSO")
                return np.nan, np.nan, []
            bac, shuf, folds = _classify_loso(
                [session_data[k]["X"] for k in sub],
                [session_data[k]["y"] for k in sub],
                sub, rng, lda_solver, lda_shrinkage,
            )
            print(f"  BAC={bac * 100:.1f}%   shuffled={shuf * 100:.1f}%")
            return bac, shuf, folds

        bac_early, shuf_early, folds_early = _loso_subset("early")
        bac_late,  shuf_late,  folds_late  = _loso_subset("late")

    # ── Within-session ────────────────────────────────────────────────────────
    within_results = {}
    if run_within:
        print("\n[Within-session] Stratified k-fold")
        for k, data in session_data.items():
            bac, shuf = _classify_within_session(
                data["X"], data["y"], n_folds, rng, lda_solver, lda_shrinkage, random_seed,
            )
            within_results[k] = {"bac": bac, "shuf": shuf, "stage": data["stage"]}
            print(f"  {k}: BAC={bac * 100:.1f}%  shuf={shuf * 100:.1f}%  [{data['stage']}]")

    # ── Time-resolved decoder ────────────────────────────────────────────────
    run_timecourse = decoder in ('timecourse', 'both')

    # tc_within : {session_key: {"acc": array, "shuf": array, "stage": str}}
    # tc_loso   : {"acc": (n_folds, n_tp), "shuf": (n_folds, n_tp),
    #              "t": array, "ids": [str], "stage_per_fold": [str]}
    tc_within = {}
    tc_loso   = {}

    if run_timecourse:
        # Reference time axis (from first valid session, trimmed to time_window)
        _ref_t = list(session_data.values())[0]["time_s"]

        # Build feature matrices for every session
        if timecourse_feature == 'windowed_auc':
            print(f"\n  Timecourse feature: windowed AUC (window={timecourse_window_s}s)")
            auc_data = {k: _build_windowed_auc(data["X"], data["time_s"], timecourse_window_s)
                        for k, data in session_data.items()}
        else:
            print("\n  Timecourse feature: cumulative AUC")
            auc_data = {k: _build_cumulative_auc(data["X"], data["time_s"])
                        for k, data in session_data.items()}

        # Within-session timecourse
        print(f"\n[Timecourse / within-session] {timecourse_feature} LDA")
        for k, data in session_data.items():
            acc, shuf = _classify_timecourse_within(
                auc_data[k], data["y"], data["time_s"],
                n_folds, rng, lda_solver, lda_shrinkage, random_seed,
            )
            tc_within[k] = {"acc": acc, "shuf": shuf, "stage": data["stage"]}
            print(f"  {k}: peak BAC={np.nanmax(acc)*100:.1f}%  [{data['stage']}]")

        # LOSO timecourse — all sessions
        print(f"\n[Timecourse / LOSO] {timecourse_feature} LDA — all sessions")
        _auc_list = [auc_data[k] for k in sd_keys]
        acc_loso, shuf_loso, loso_ids = _classify_timecourse_loso(
            _auc_list, y_list, _ref_t, sd_keys, rng, lda_solver, lda_shrinkage,
        )
        tc_loso["all"] = {
            "acc": acc_loso, "shuf": shuf_loso, "t": _ref_t,
            "ids": loso_ids,
            "stage_per_fold": [session_data.get(s, {}).get("stage", "mid")
                                for s in loso_ids],
        }

        # LOSO timecourse — early / late subsets
        for stage_label in ("early", "late"):
            sub = [k for k in sd_keys if session_data[k]["stage"] == stage_label]
            if len(sub) < 2:
                tc_loso[stage_label] = None
                continue
            acc_s, shuf_s, ids_s = _classify_timecourse_loso(
                [auc_data[k] for k in sub],
                [session_data[k]["y"] for k in sub],
                _ref_t, sub, rng, lda_solver, lda_shrinkage,
            )
            tc_loso[stage_label] = {
                "acc": acc_s, "shuf": shuf_s, "t": _ref_t, "ids": ids_s,
                "stage_per_fold": [stage_label] * len(ids_s),
            }
            print(f"  {stage_label}: {len(ids_s)} LOSO folds")

        # ── Save CSV ──────────────────────────────────────────────────────────────
    csv_path = output_path + sep + f"LDAoutput_{file_tag}.csv"
    print(f"\nSaving CSV → {csv_path}")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Session", "CV_type", "Label_encoding", "BAC_pct", "Stage",
                          "Trial_types", "N_classes", "Alignment", "Time_window"])
        tw_str = str(time_window)

        for folds, cv_tag in [(folds_all,   "LOSO_all"),
                               (folds_early, "LOSO_early"),
                               (folds_late,  "LOSO_late")]:
            for sd, bac, shuf in folds:
                stage   = session_data.get(sd, {}).get("stage",    "unknown")
                n_cls   = session_data.get(sd, {}).get("n_classes", "unknown")
                for enc, val in [("actual", bac), ("shuffled", shuf)]:
                    writer.writerow([sd, cv_tag, enc, round(val * 100, 2),
                                     stage, tt_label, n_cls, alignment, tw_str])

        for sd, res in within_results.items():
            n_cls = session_data.get(sd, {}).get("n_classes", "unknown")
            for enc, val in [("actual", res["bac"]), ("shuffled", res["shuf"])]:
                writer.writerow([sd, "within_session", enc, round(val * 100, 2),
                                  res["stage"], tt_label, n_cls, alignment, tw_str])

        # Timecourse rows — one row per (session, time_point, encoding)
        if run_timecourse:
            writer.writerow([])  # blank separator
            writer.writerow(["Session", "CV_type", "Label_encoding", "Time_s",
                             "BAC_pct", "Stage", "Trial_types", "N_classes",
                             "Alignment", "Time_window"])
            for sd, res in tc_within.items():
                t_ax  = session_data[sd]["time_s"]
                n_cls = session_data[sd]["n_classes"]
                for ti, (bac, shuf) in enumerate(zip(res["acc"], res["shuf"])):
                    for enc, val in [("actual", bac), ("shuffled", shuf)]:
                        writer.writerow([sd, "tc_within", enc,
                                         round(float(t_ax[ti]), 4),
                                         round(float(val) * 100, 2) if not np.isnan(val) else "",
                                         res["stage"], tt_label, n_cls, alignment, tw_str])
            for subset_label, tc in tc_loso.items():
                if tc is None:
                    continue
                n_tp = tc["acc"].shape[1]   # actual matrix width (may be truncated)
                t_ax = tc["t"][:n_tp]
                for fold_i, sd in enumerate(tc["ids"]):
                    stage = tc["stage_per_fold"][fold_i]
                    n_cls = session_data.get(sd, {}).get("n_classes", "unknown")
                    for ti in range(n_tp):
                        bac  = tc["acc"][fold_i, ti]
                        shuf = tc["shuf"][fold_i, ti]
                        for enc, val in [("actual", bac), ("shuffled", shuf)]:
                            writer.writerow([sd, f"tc_loso_{subset_label}", enc,
                                             round(float(t_ax[ti]), 4),
                                             round(float(val) * 100, 2) if not np.isnan(val) else "",
                                             stage, tt_label, n_cls, alignment, tw_str])

    # ── Plots ─────────────────────────────────────────────────────────────────
    pdf_path = output_path + sep + f"LDAoutput_{file_tag}.pdf"
    print(f"Saving PDF  → {pdf_path}")

    with PdfPages(pdf_path) as pdf:

        # Page 1: LOSO — all sessions
        fig, ax = plt.subplots(figsize=(4, 4))
        if folds_all:
            _bar_with_scatter(
                ax,
                {"All sessions": {
                    "actual":   [b * 100 for _, b, _ in folds_all],
                    "shuffled": [s * 100 for _, _, s in folds_all],
                }},
                title=f"LOSO: AMdepth ({tt_label})\n(all sessions)",
                random_seed=random_seed,
                chance=chance_pct,
            )
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 2: LOSO — early vs. late
        fig, ax = plt.subplots(figsize=(5, 4))
        plot_data = {}
        if folds_early:
            plot_data["Early training"] = {
                "actual":   [b * 100 for _, b, _ in folds_early],
                "shuffled": [s * 100 for _, _, s in folds_early],
            }
        if folds_late:
            plot_data["Late training"] = {
                "actual":   [b * 100 for _, b, _ in folds_late],
                "shuffled": [s * 100 for _, _, s in folds_late],
            }
        if plot_data:
            _bar_with_scatter(ax, plot_data,
                title=f"LOSO by stage: AMdepth ({tt_label})",
                random_seed=random_seed,
                chance=chance_pct,
            )
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 3: Within-session per-session
        if within_results:
            fig, ax = plt.subplots(figsize=(max(5, len(within_results) * 0.9), 4))
            _plot_per_session_bars(ax, within_results,
                title=f"Within-session (k-fold): AMdepth ({tt_label})",
                random_seed=random_seed,
                chance=chance_pct,
            )
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # ── Timecourse pages ──────────────────────────────────────────────────
        if run_timecourse:
            # Full reference time axis — each plot trims this to its own matrix width
            t_ref_full = np.array(list(session_data.values())[0]["time_s"])

            def _tc_mean_sem(matrix):
                """(n_folds, n_tp) → (mean, sem) arrays, NaN-safe."""
                mean = np.nanmean(matrix, axis=0)
                n    = np.sum(~np.isnan(matrix), axis=0)
                sem  = np.nanstd(matrix, axis=0) / np.sqrt(np.maximum(n, 1))
                return mean, sem

            def _stack_tc(session_subset):
                """
                Stack acc/shuf arrays from a dict of tc_within entries,
                truncating every array to the shortest length before stacking.
                Returns (stacked_acc, stacked_shuf, trimmed_t).
                """
                min_tp = min(len(v["acc"]) for v in session_subset.values())
                acc  = np.array([v["acc"][:min_tp]  for v in session_subset.values()])
                shuf = np.array([v["shuf"][:min_tp] for v in session_subset.values()])
                t    = t_ref_full[:min_tp]
                return acc, shuf, t

            # Page: Within-session timecourse — all sessions mean ± SEM
            fig, ax = plt.subplots(figsize=(6, 4))
            if tc_within:
                all_acc, all_shuf, t_plot = _stack_tc(tc_within)
                m_acc,  s_acc  = _tc_mean_sem(all_acc)
                m_shuf, s_shuf = _tc_mean_sem(all_shuf)
                _plot_timecourse(ax, t_plot, m_acc, s_acc, m_shuf, s_shuf,
                                 _COLOR_MID, "All sessions", chance=chance_pct)
                ax.set_title(f"Timecourse (within-session)\nAMdepth ({tt_label})",
                             fontsize=10)
                ax.legend(frameon=False, fontsize=8)
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

            # Page: Within-session timecourse — early vs. late
            fig, ax = plt.subplots(figsize=(6, 4))
            for stage_label, color in [("early", _COLOR_EARLY), ("late", _COLOR_LATE)]:
                subset = {k: v for k, v in tc_within.items()
                          if v["stage"] == stage_label}
                if not subset:
                    continue
                mat_acc, mat_shuf, t_plot = _stack_tc(subset)
                m_acc,  s_acc  = _tc_mean_sem(mat_acc)
                m_shuf, s_shuf = _tc_mean_sem(mat_shuf)
                _plot_timecourse(ax, t_plot, m_acc, s_acc, m_shuf, s_shuf,
                                 color, stage_label.capitalize(), chance=chance_pct)
            ax.set_title(f"Timecourse (within-session) by stage\nAMdepth ({tt_label})",
                         fontsize=10)
            ax.legend(frameon=False, fontsize=8)
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

            # Page: LOSO timecourse — all sessions mean ± SEM
            fig, ax = plt.subplots(figsize=(6, 4))
            tc_all = tc_loso.get("all")
            if tc_all is not None and tc_all["acc"].size > 0:
                n_tp   = tc_all["acc"].shape[1]
                t_plot = tc_all["t"][:n_tp]
                m_acc,  s_acc  = _tc_mean_sem(tc_all["acc"])
                m_shuf, s_shuf = _tc_mean_sem(tc_all["shuf"])
                _plot_timecourse(ax, t_plot, m_acc, s_acc, m_shuf, s_shuf,
                                 _COLOR_MID, "All sessions", chance=chance_pct)
            ax.set_title(f"Timecourse (LOSO)\nAMdepth ({tt_label})", fontsize=10)
            ax.legend(frameon=False, fontsize=8)
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

            # Page: LOSO timecourse — early vs. late
            fig, ax = plt.subplots(figsize=(6, 4))
            for stage_label, color in [("early", _COLOR_EARLY), ("late", _COLOR_LATE)]:
                tc_s = tc_loso.get(stage_label)
                if tc_s is None or tc_s["acc"].size == 0:
                    continue
                n_tp   = tc_s["acc"].shape[1]
                t_plot = tc_s["t"][:n_tp]
                m_acc,  s_acc  = _tc_mean_sem(tc_s["acc"])
                m_shuf, s_shuf = _tc_mean_sem(tc_s["shuf"])
                _plot_timecourse(ax, t_plot, m_acc, s_acc, m_shuf, s_shuf,
                                 color, stage_label.capitalize(), chance=chance_pct)
            ax.set_title(f"Timecourse (LOSO) by stage\nAMdepth ({tt_label})",
                         fontsize=10)
            ax.legend(frameon=False, fontsize=8)
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

    print(f"\n  Done. Outputs written to {output_path}")
