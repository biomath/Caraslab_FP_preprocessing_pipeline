"""Matches behavioral trials to camera frames using per-frame timestamps, the way spout timestamps are matched.

Cameras drop frames, so frame number cannot be derived from the nominal frame
rate alone (``Trial_onset * fps`` drifts by one frame for every frame lost
earlier in the session). Instead this module works off a per-frame timestamp
file — the camera analogue of ``*_spoutTimestamps.csv``::

    Subj_id,Session_id,Cam_frame_onset
    SUBJ-ID-718,FP-Aversive-240610-170741,0.033215
    ...

with one row per acquired frame, in acquisition order, in the same
behavioral/photometry timebase as ``Trial_onset``. Frame numbers are the row
positions in that file (``0`` for the first row by default, matching the
0-based ``frame_idx`` column of a SLEAP ``*.analysis.csv``), so a dropped
frame shifts every subsequent frame number by exactly the right amount and
shows up as a gap in ``Cam_frame_onset`` rather than as silent drift.

The nominal frame rate is still used to lay out fixed-length per-trial frame
windows (see :func:`get_trial_frames`), but it is only a target grid: each
grid point is filled with the *actual* nearest frame, and how far off that
frame landed is reported alongside it.
"""
import platform
from re import split
from os.path import sep
from glob import glob
from copy import deepcopy

import numpy as np
from pandas import DataFrame, read_csv

from helpers.preprocess_files import load_session_files
from helpers.date_utils import find_date_in_tag, find_timestamp_in_tag

# Tweak the regex file separator for cross-platform compatibility
if platform.system() == 'Windows':
    REGEX_SEP = sep * 2
else:
    REGEX_SEP = sep

# Column holding each frame's acquisition time in the camera timestamp file
CAM_ONSET_COLUMN = 'Cam_frame_onset'


def get_frame_onsets(cam_key_times):
    """Pull the frame-onset timestamps out of a camera timestamp table.

    Parameters
    ----------
    cam_key_times : pandas.DataFrame or array_like
        Contents of a session's camera timestamp file (must have a
        ``'Cam_frame_onset'`` column), or the onset array itself.

    Returns
    -------
    numpy.ndarray of float
        Frame onset times (s), in acquisition order.

    Raises
    ------
    ValueError
        If the table has no ``'Cam_frame_onset'`` column, if it is empty, or
        if the timestamps are not strictly increasing (which would mean the
        rows aren't in acquisition order and frame numbers can't be trusted).
    """
    if isinstance(cam_key_times, DataFrame):
        if CAM_ONSET_COLUMN not in cam_key_times.columns:
            raise ValueError(f"No '{CAM_ONSET_COLUMN}' column found in the camera timestamp file")
        frame_onsets = cam_key_times[CAM_ONSET_COLUMN].values.astype(float)
    else:
        frame_onsets = np.asarray(cam_key_times, dtype=float)

    if len(frame_onsets) == 0:
        raise ValueError('Camera timestamp file contains no frames')

    if np.any(np.diff(frame_onsets) <= 0):
        raise ValueError(f"'{CAM_ONSET_COLUMN}' must be strictly increasing "
                         '(rows are expected in frame acquisition order)')

    return frame_onsets


def estimate_cam_fps(frame_onsets):
    """Estimate the camera frame rate from the median inter-frame interval.

    The median (rather than the mean) is used so that dropped frames, which
    show up as occasional double-length intervals, don't drag the estimate
    down.

    Parameters
    ----------
    frame_onsets : array_like of float
        Frame onset times (s), in acquisition order.

    Returns
    -------
    float
        Estimated frame rate in frames per second.
    """
    return 1. / float(np.median(np.diff(np.asarray(frame_onsets, dtype=float))))


def count_dropped_frames(frame_onsets, cam_fps=None, drop_tolerance=1.5):
    """Count frames missing from a session, from gaps in the frame onsets.

    Parameters
    ----------
    frame_onsets : array_like of float
        Frame onset times (s), in acquisition order.
    cam_fps : float or None, optional
        Nominal frame rate. If ``None`` (default) it is estimated with
        :func:`estimate_cam_fps`.
    drop_tolerance : float, optional
        An inter-frame interval longer than ``drop_tolerance / cam_fps``
        counts as a gap. Default 1.5 (i.e. halfway to a doubled interval).

    Returns
    -------
    n_dropped : int
        Estimated number of missing frames, summed over all gaps.
    n_gaps : int
        Number of intervals that exceeded the tolerance.
    """
    frame_onsets = np.asarray(frame_onsets, dtype=float)
    if cam_fps is None:
        cam_fps = estimate_cam_fps(frame_onsets)

    intervals = np.diff(frame_onsets)
    gaps = intervals > (drop_tolerance / cam_fps)
    n_dropped = int(np.rint(intervals[gaps] * cam_fps - 1).sum()) if gaps.any() else 0

    return n_dropped, int(gaps.sum())


def find_nearest_frames(frame_onsets, times, first_frame_index=0, max_frame_error=None):
    """Find the camera frame acquired closest to each of a set of times.

    Parameters
    ----------
    frame_onsets : array_like of float
        Frame onset times (s), in acquisition order (see
        :func:`get_frame_onsets`).
    times : array_like of float
        Times (s) to look up, in the same timebase. NaN entries are allowed
        and come back as frame ``-1``.
    first_frame_index : int, optional
        Frame number of the first row of the timestamp file. Default 0, to
        match the 0-based ``frame_idx`` of SLEAP analysis files.
    max_frame_error : float or None, optional
        Maximum acceptable ``|frame time - requested time|`` in seconds.
        Lookups exceeding it are marked invalid — that is what a dropped
        frame at the requested moment looks like. ``None`` (default) accepts
        any distance.

    Returns
    -------
    frame_numbers : numpy.ndarray of int
        Nearest frame number for each time; ``-1`` for NaN times.
    frame_times : numpy.ndarray of float
        Acquisition time of each matched frame; NaN where none was matched.
    frame_errors : numpy.ndarray of float
        ``frame_times - times``; positive means the frame came after the
        requested time.
    frame_valid : numpy.ndarray of bool
        False for NaN times and for lookups outside ``max_frame_error``.
    """
    frame_onsets = np.asarray(frame_onsets, dtype=float)
    times = np.asarray(times, dtype=float)

    is_nan = np.isnan(times)
    safe_times = np.where(is_nan, frame_onsets[0], times)

    # Insertion point, then pick whichever of the two neighboring frames is closer
    right_positions = np.searchsorted(frame_onsets, safe_times, side='left')
    right_positions = np.clip(right_positions, 0, len(frame_onsets) - 1)
    left_positions = np.clip(right_positions - 1, 0, len(frame_onsets) - 1)

    left_distances = np.abs(frame_onsets[left_positions] - safe_times)
    right_distances = np.abs(frame_onsets[right_positions] - safe_times)
    positions = np.where(left_distances <= right_distances, left_positions, right_positions)

    frame_times = frame_onsets[positions]
    frame_errors = frame_times - safe_times

    frame_valid = ~is_nan
    if max_frame_error is not None:
        frame_valid &= np.abs(frame_errors) <= max_frame_error

    frame_numbers = positions + first_frame_index
    frame_numbers = np.where(is_nan, -1, frame_numbers).astype(int)
    frame_times = np.where(is_nan, np.nan, frame_times)
    frame_errors = np.where(is_nan, np.nan, frame_errors)

    return frame_numbers, frame_times, frame_errors, frame_valid


def match_camera_frames_to_trials(info_key_times, cam_key_times, first_frame_index=0, max_frame_error=None):
    """Add the camera frame numbers of each trial's events to a trialInfo table.

    Trial onset is the anchor: ``Trial_onset_frame`` is the frame acquired
    closest to ``Trial_onset``, looked up in the per-frame timestamps rather
    than computed from the frame rate, so dropped frames don't accumulate
    error. ``Trial_onset_frame_error`` reports how far that frame landed from
    the true onset, which is the quantity to check when a trial looks
    misaligned.

    Parameters
    ----------
    info_key_times : pandas.DataFrame
        Contents of a session's ``*_trialInfo.csv``; must contain
        ``'Trial_onset'`` (s). ``'Trial_offset'`` and ``'RespLatency'`` are
        used if present.
    cam_key_times : pandas.DataFrame or array_like
        Contents of the session's camera timestamp file (with a
        ``'Cam_frame_onset'`` column), or the onset array itself.
    first_frame_index : int, optional
        Frame number of the first row of the timestamp file. Default 0.
    max_frame_error : float or None, optional
        Maximum acceptable distance (s) between a trial event and its matched
        frame; see :func:`find_nearest_frames`. Default ``None``.

    Returns
    -------
    pandas.DataFrame
        Copy of ``info_key_times`` with these columns appended:

        ``Trial_onset_frame``
            Frame acquired nearest to ``Trial_onset``.
        ``Trial_onset_frame_time``
            Acquisition time of that frame.
        ``Trial_onset_frame_error``
            ``Trial_onset_frame_time - Trial_onset`` (s).
        ``Trial_onset_frame_valid``
            False when no frame landed within ``max_frame_error``.
        ``Trial_offset_frame``
            Frame nearest ``Trial_offset`` (only if that column exists).
        ``Response_frame``
            Frame nearest ``Trial_onset + RespLatency`` (only if
            ``RespLatency`` exists); ``-1`` where the latency is NaN.

    Raises
    ------
    ValueError
        If ``info_key_times`` has no ``'Trial_onset'`` column, or the camera
        timestamps are unusable (see :func:`get_frame_onsets`).
    """
    if 'Trial_onset' not in info_key_times.columns:
        raise ValueError("No 'Trial_onset' column found in the trialInfo file")

    frame_onsets = get_frame_onsets(cam_key_times)
    matched_key_times = info_key_times.copy()

    onset_frames, onset_frame_times, onset_errors, onset_valid = find_nearest_frames(
        frame_onsets, matched_key_times['Trial_onset'].values, first_frame_index, max_frame_error)

    matched_key_times['Trial_onset_frame'] = onset_frames
    matched_key_times['Trial_onset_frame_time'] = onset_frame_times
    matched_key_times['Trial_onset_frame_error'] = onset_errors
    matched_key_times['Trial_onset_frame_valid'] = onset_valid

    if 'Trial_offset' in matched_key_times.columns:
        matched_key_times['Trial_offset_frame'] = find_nearest_frames(
            frame_onsets, matched_key_times['Trial_offset'].values, first_frame_index, max_frame_error)[0]

    if 'RespLatency' in matched_key_times.columns:
        response_times = matched_key_times['Trial_onset'].values + matched_key_times['RespLatency'].values
        matched_key_times['Response_frame'] = find_nearest_frames(
            frame_onsets, response_times, first_frame_index, max_frame_error)[0]

    return matched_key_times


def get_trial_frames(info_key_times, cam_key_times, window_start_end, cam_fps=None,
                     first_frame_index=0, max_frame_error=None, trial_columns=None):
    """Build a fixed-length window of camera frames around each trial's onset.

    The window is laid out as a nominal time grid relative to trial onset
    (``0, 1/cam_fps, 2/cam_fps, ...``), and each grid point is filled with the
    frame actually acquired nearest to it. Every trial therefore yields the
    same number of rows — so the result reshapes to (trials x frames) or
    merges straight onto a scoring file's ``frame_idx`` column — while
    dropped frames surface as a large ``Frame_time_error`` / a False
    ``Frame_valid`` instead of silently shifting the alignment.

    Parameters
    ----------
    info_key_times : pandas.DataFrame
        Contents of a session's ``*_trialInfo.csv``; must contain
        ``'Trial_onset'``.
    cam_key_times : pandas.DataFrame or array_like
        Camera timestamp table (or onset array); see
        :func:`get_frame_onsets`.
    window_start_end : sequence of two float
        Window around trial onset in seconds, e.g. ``[-1, 3]``; the first
        element should be negative (or zero) for a pre-onset baseline.
    cam_fps : float or None, optional
        Frame rate defining the nominal grid spacing. ``None`` (default)
        estimates it from the timestamps with :func:`estimate_cam_fps`.
    first_frame_index : int, optional
        Frame number of the first row of the timestamp file. Default 0.
    max_frame_error : float or None, optional
        Maximum distance (s) between a grid point and its matched frame
        before that row is flagged invalid. ``None`` (default) uses
        ``1 / cam_fps``, i.e. one frame interval — which flags exactly the
        grid points whose own frame is missing.
    trial_columns : list of str or None, optional
        Extra trial-level columns from ``info_key_times`` to repeat onto
        every frame. Columns not present are skipped. Default ``None``
        carries ``'TrialID'`` alone.

    Returns
    -------
    pandas.DataFrame
        Long format, one row per (trial, grid point), with columns:
        the requested trial columns, ``Trial_index`` (0-based row position in
        ``info_key_times``), ``Trial_onset``, ``Rel_frame`` (grid position,
        0 at onset), ``Rel_time`` (``Rel_frame / cam_fps``, the nominal
        offset), ``Frame_idx`` (the matched frame's number, ``-1`` if none),
        ``Frame_time`` (its acquisition time), ``Time_from_trial_onset``
        (``Frame_time - Trial_onset``, the actual offset),
        ``Frame_time_error`` (actual minus nominal offset) and
        ``Frame_valid``.
    """
    if 'Trial_onset' not in info_key_times.columns:
        raise ValueError("No 'Trial_onset' column found in the trialInfo file")

    frame_onsets = get_frame_onsets(cam_key_times)

    if cam_fps is None:
        cam_fps = estimate_cam_fps(frame_onsets)
    if max_frame_error is None:
        max_frame_error = 1. / cam_fps

    if trial_columns is None:
        trial_columns = ['TrialID']
    trial_columns = [column for column in trial_columns if column in info_key_times.columns]

    trial_onsets = info_key_times['Trial_onset'].values.astype(float)
    n_trials = len(trial_onsets)

    # Nominal grid, shared by every trial so window lengths stay identical
    rel_frames = np.arange(int(np.floor(window_start_end[0] * cam_fps)),
                           int(np.ceil(window_start_end[1] * cam_fps)) + 1)
    n_frames = len(rel_frames)
    rel_times = rel_frames / cam_fps

    requested_times = (trial_onsets[:, np.newaxis] + rel_times[np.newaxis, :]).ravel()
    frame_numbers, frame_times, frame_errors, frame_valid = find_nearest_frames(
        frame_onsets, requested_times, first_frame_index, max_frame_error)

    trial_frames = DataFrame({
        'Trial_index': np.repeat(np.arange(n_trials), n_frames),
        'Trial_onset': np.repeat(trial_onsets, n_frames),
        'Rel_frame': np.tile(rel_frames, n_trials),
        'Rel_time': np.tile(rel_times, n_trials),
        'Frame_idx': frame_numbers,
        'Frame_time': frame_times,
        'Time_from_trial_onset': frame_times - np.repeat(trial_onsets, n_frames),
        'Frame_time_error': frame_errors,
        'Frame_valid': frame_valid,
    })

    for column in reversed(trial_columns):
        trial_frames.insert(0, column, np.repeat(info_key_times[column].values, n_frames))

    return trial_frames


def load_camera_timestamps(recording_path, settings_dict):
    """Locate and load the camera timestamp file for one recording.

    Globs ``settings_dict['CAMERA_TIMESTAMPS_PATH']`` (defaulting to
    ``'KEYS_PATH'``) for ``<subject>*<date>*<timestamp>*<suffix>``, using the
    same subject/date/timestamp convention as
    :func:`~helpers.preprocess_files.load_session_files`.

    Parameters
    ----------
    recording_path : str
        Path to the recording's signal file; only its filename is used.
    settings_dict : dict
        Pipeline settings; uses ``'CAMERA_TIMESTAMPS_PATH'`` (optional,
        defaults to ``'KEYS_PATH'``) and ``'CAMERA_TIMESTAMPS_SUFFIX'``
        (optional, defaults to ``'*camTimestamps.csv'``).

    Returns
    -------
    pandas.DataFrame or None
        Contents of the matched camera timestamp file, or ``None`` if no
        file matched (a message is printed in that case).
    """
    cam_path = settings_dict.get('CAMERA_TIMESTAMPS_PATH', settings_dict['KEYS_PATH'])
    cam_suffix = settings_dict.get('CAMERA_TIMESTAMPS_SUFFIX', '*camTimestamps.csv')

    recording_id = split(REGEX_SEP, recording_path)[-1][:-4]  # strip the fixed-length ".csv"
    subject_id = split('_*_', recording_id)[0]
    session_tag = split('_*_', recording_id)[1]

    cam_file_paths = glob(cam_path + sep + subject_id + '*' + find_date_in_tag(session_tag) + '*' +
                          find_timestamp_in_tag(session_tag) + cam_suffix)

    if len(cam_file_paths) == 0:
        print('Camera timestamp file not found for ' + recording_id, flush=True)
        return None

    return read_csv(cam_file_paths[0])


def add_camera_frames_to_trialInfo(input_list):
    """Add camera-frame columns to each session's ``trialInfo.csv`` and rewrite it.

    Pipeline-style worker following the same pattern (and tuple-argument
    convention) as
    :func:`~helpers.recalculate_ePsych_responseLatency.recalculate_ePsych_responseLatency`,
    so it can be used directly with ``multiprocessing.Pool.map``. For each
    recording it loads the session's key files and camera timestamp file,
    runs :func:`match_camera_frames_to_trials`, prints a dropped-frame
    summary for the session, and writes the augmented table back to
    ``SETTINGS_DICT['KEYS_PATH']``.

    Parameters
    ----------
    input_list : tuple of (list of str, dict)
        Packed positional argument ``(session_date_paths, SETTINGS_DICT)``.

        session_date_paths : list of str
            Recording key-file paths (as accepted by
            :func:`~helpers.preprocess_files.load_session_files`).
        SETTINGS_DICT : dict
            Pipeline settings; must include ``'KEYS_PATH'``,
            ``'EXPERIMENT_TYPE'`` and ``'TRIAL_OR_RESPONSE_ALIGNED'`` (str or
            list — if a list, only its first element is used, since frames
            are always matched to trial onset). Optional:
            ``'CAMERA_TIMESTAMPS_PATH'`` and ``'CAMERA_TIMESTAMPS_SUFFIX'``
            (see :func:`load_camera_timestamps`), ``'CAMERA_FRAME_RATE'``
            (fps; ``None`` or absent estimates it from the timestamps, and it
            is only used for the dropped-frame report and the default
            ``max_frame_error``), ``'CAMERA_FIRST_FRAME_INDEX'`` (default 0)
            and ``'CAMERA_MAX_FRAME_ERROR'`` (s; default ``1 / cam_fps``).

    Returns
    -------
    None
        Side effect only: overwrites each session's ``trialInfo.csv`` with
        the frame columns appended. Sessions whose key files or camera
        timestamps can't be resolved are skipped with a printed message.
    """
    (session_date_paths, SETTINGS_DICT) = input_list

    run_settings = deepcopy(SETTINGS_DICT)

    # Same dummy fix as recalculate_ePsych_responseLatency so this doesn't break
    # when the alignment setting is a list
    if type(run_settings['TRIAL_OR_RESPONSE_ALIGNED']) != str:
        assert type(run_settings['TRIAL_OR_RESPONSE_ALIGNED']) == list, \
            'TRIAL_OR_RESPONSE_ALIGNED must be a string or a list'
        run_settings['TRIAL_OR_RESPONSE_ALIGNED'] = run_settings['TRIAL_OR_RESPONSE_ALIGNED'][0]

    first_frame_index = run_settings.get('CAMERA_FIRST_FRAME_INDEX', 0)

    save_dir = run_settings['KEYS_PATH']

    for recording_path in session_date_paths:
        subj_date, info_key_times, _, _, _ = load_session_files(recording_path, run_settings)

        if info_key_times is None:
            print('Something weird with: ' + recording_path + '. Could not gather trial info \n\n')
            continue

        cam_key_times = load_camera_timestamps(recording_path, run_settings)

        if cam_key_times is None:
            print('Something weird with: ' + recording_path + '. Could not gather camera frame times\n\n')
            continue

        frame_onsets = get_frame_onsets(cam_key_times)

        cam_fps = run_settings.get('CAMERA_FRAME_RATE', None)
        if cam_fps is None:
            cam_fps = estimate_cam_fps(frame_onsets)
        max_frame_error = run_settings.get('CAMERA_MAX_FRAME_ERROR', 1. / cam_fps)

        matched_key_times = match_camera_frames_to_trials(info_key_times, frame_onsets,
                                                          first_frame_index=first_frame_index,
                                                          max_frame_error=max_frame_error)

        n_dropped, n_gaps = count_dropped_frames(frame_onsets, cam_fps)
        n_unmatched = int((~matched_key_times['Trial_onset_frame_valid']).sum())
        print(f'{subj_date}: {len(frame_onsets)} frames at ~{cam_fps:.2f} fps '
              f'({n_dropped} dropped across {n_gaps} gaps); '
              f'{len(matched_key_times) - n_unmatched}/{len(matched_key_times)} trial onsets matched to a frame '
              f'within {max_frame_error:.3f} s', flush=True)

        matched_key_times.to_csv(save_dir + sep + split(REGEX_SEP, recording_path)[-1], index=False)
