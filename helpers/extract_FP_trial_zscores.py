"""Core signal-extraction engine: slices per-trial dF/F windows, baseline z-scores them, and hands off to plotting/measurement.

Notes
-----
This module relies on ``np`` (numpy) and ``sep`` (``os.path.sep``) being
brought into its namespace via the ``from helpers.plotting_and_measurements_helpers
import *`` wildcard import below, rather than importing them directly itself.
"""
import platform

from copy import deepcopy

import pandas as pd

from scipy.signal import decimate
from scipy.stats import mode

from helpers.plotting_and_measurements_helpers import *
from helpers.preprocess_files import preprocess_files
from helpers.stopwatch import tic, toc


# Tweak the regex file separator for cross-platform compatibility
if platform.system() == 'Windows':
    REGEX_SEP = sep * 2
else:
    REGEX_SEP = sep

# Tolerance (s) for matching the outcome-triggering spout offset by value. Well above float64 roundoff,
# well below real inter-event gaps.
TRIGGER_OFFSET_MATCH_TOL = 1e-6

# Trial-type buckets where a NaN response latency is an expected, non-anomalous outcome
# (the animal genuinely produced no response), as opposed to a data-collection glitch on a
# trial type that normally has one (Hit, False alarm, Miss (shock)). When response-aligned,
# these get a synthetic alignment point (trial_onset + 1s) instead of an undefined window.
NO_RESPONSE_TRIAL_TYPES = {'Miss (no shock)', 'Miss', 'Reject'}

# AppetitiveAM catch-trial outcomes (no sound is played; trial onset is where it would have been)
CATCH_TRIAL_TYPES = {'Reject', 'False alarm'}

# AppetitiveAM outcomes where the animal leaves/stays on the platform without a sound-driven baseline:
# their baseline comes from the quiet period on the platform just before Platform_offset
PLATFORM_BASELINE_TRIAL_TYPES = {'Abort', 'Reject', 'False alarm'}

# AppetitiveAM: key-file column holding the absolute timestamp each alignment mode is anchored to.
# (trial_aligned is the trial onset itself, i.e. Sound_onset, copied into Trial_onset by run_zscore_extraction.)
APPETITIVE_ALIGN_EVENT_COLS = {
    'trial_aligned': 'Sound_onset',
    'response_aligned': 'Platform_offset',
    'reward_aligned': 'Trough_onset',
    'pellet_aligned': 'Pellet_onset',
}

# Alignment modes anchored to an explicit trialInfo.csv event column for every paradigm (not only
# AppetitiveAM). Pellet_onset is written per trial from *_pelletTimestamps.csv; trials without a
# pellet (NaN) are skipped by __get_trialID_dff_signal.
EVENT_ALIGN_COLS = {
    'pellet_aligned': 'Pellet_onset',
}


def _spout_rate_in_window(event_times, win_start, win_end):
    """Count spout events of `event_times` falling in [win_start, win_end) and convert to Hz."""
    n_events = np.count_nonzero((event_times >= win_start) & (event_times < win_end))
    return n_events / (win_end - win_start)


def __get_trialID_dff_signal(processed_signal, key_times_df, trial_type,
                             signal_start_for_zscore=-2.,
                             signal_end_for_zscore=4.,
                             baseline_start_for_zscore=0.,
                             baseline_end_for_zscore=1.,
                             auc_start_for_zscore=0.,
                             auc_end_for_zscore=1.,
                             response_latency_filter=False,
                             align_to_response=False,
                             use_nonAM_baseline=False,
                             subtract_405=True,
                             ms_latency_values=False,
                             recording_fs=None,
                             align_event_col=None,
                             platform_bouts=None,
                             use_platform_baseline=False):
    """Slice per-trial dF/F and baseline signal windows out of a continuous recording.

    Iterates over every trial row in ``key_times_df``, optionally filters by
    response latency, and computes the trial-window and baseline-window
    signal (aligned either to trial onset or to response time) for each
    remaining trial. Reminder trials are kept (not skipped) and flagged via
    the ``Reminder`` field in the returned info tuple.

    Parameters
    ----------
    processed_signal : pandas.DataFrame
        Continuous recording with at least a ``'Time'`` column and either
        ``'Ch465_dff'`` or ``'Ch465_mV'`` (selected via ``subtract_405``).
    key_times_df : pandas.DataFrame
        Per-trial event/behavior table for the current trial type (column
        names are lower-cased in place on entry to normalize
        Aversive/Appetitive paradigm naming differences).
    trial_type : str
        Name of the trial-type bucket ``key_times_df`` was filtered to by the caller
        (e.g. ``'Hit'``/``'Miss'``/``'Reject'``/``'False alarm'`` for 1IFC,
        ``'Hit (all)'``/``'Miss (no shock)'``/etc. for AversiveAM). Used, when
        response-aligned, to decide whether a NaN response latency is an expected
        non-response (see ``NO_RESPONSE_TRIAL_TYPES``) rather than a data glitch.
    signal_start_for_zscore : float, optional
        Start of the extraction window, in seconds relative to the
        alignment point. Default -2.0.
    signal_end_for_zscore : float, optional
        End of the extraction window, in seconds relative to the alignment
        point. Default 4.0.
    baseline_start_for_zscore : float, optional
        Start of the baseline window, in seconds relative to the alignment
        point (or to trial onset if ``use_nonAM_baseline`` is True).
        Default 0.0.
    baseline_end_for_zscore : float, optional
        End of the baseline window, in seconds relative to the alignment
        point (or to trial onset if ``use_nonAM_baseline`` is True).
        Default 1.0.
    auc_start_for_zscore : float, optional
        Start of the AUC/response window, in seconds relative to the
        alignment point, used here to compute spout event rates over the
        same window later used for AUC/peak measurement. When response-aligned,
        the spout offset that produced ``RespLatency`` (at ``trial_onset +
        RespLatency``, which coincides with this window's start when this is 0)
        is excluded from the response-window spout-offset rate by value match
        (tolerance ``TRIGGER_OFFSET_MATCH_TOL``) so it is not double-counted.
        Default 0.0.
    auc_end_for_zscore : float, optional
        End of the AUC/response window, in seconds relative to the
        alignment point. Default 1.0.
    response_latency_filter : float or bool, optional
        Minimum response latency (seconds) required to keep a trial; trials
        below this are skipped. ``False``/``0`` disables filtering. Default False.
    align_to_response : bool, optional
        If True, align the signal/baseline windows to response time instead
        of trial onset. Default False.
    use_nonAM_baseline : bool, optional
        If True, always take the baseline window relative to trial onset
        (before sound onset) even when ``align_to_response`` is True.
        Default False.
    subtract_405 : bool, optional
        If True, use the 405-fit-subtracted ``'Ch465_dff'`` column; if
        False, use the raw ``'Ch465_mV'`` column. Default True.
    ms_latency_values : bool, optional
        If True, response-latency columns are assumed to be in milliseconds
        and are divided by 1000 before use. Default False.
    recording_fs : float or None, optional
        Sampling rate (Hz) of ``processed_signal``, used to truncate
        signal/baseline snippets to their exact expected length (correcting
        for off-by-a-few-samples variation from downsampling). If ``None``,
        no length truncation is applied.
    align_event_col : str or None, optional
        Name of a ``key_times_df`` column (case-insensitive) holding the
        absolute timestamp to align each trial to (used by AppetitiveAM:
        ``Platform_offset`` for response-aligned, ``Trough_onset`` for
        reward-aligned; any paradigm: ``Pellet_onset`` for pellet-aligned). Overrides ``align_to_response`` and the
        ``RespLatency``-based alignment. Trials where this timestamp is NaN
        (e.g., no reward was collected) are skipped. If ``None`` (default),
        alignment is to ``trial_onset`` (+ ``RespLatency`` if
        ``align_to_response``). Trials whose ``trial_onset`` is NaN (e.g.,
        AppetitiveAM aborts, which have no ``Sound_onset``) are skipped
        whenever the baseline needs it (``use_nonAM_baseline``) or the
        alignment is trial onset.
    platform_bouts : numpy.ndarray or None, optional
        (N, 2) array of ``[Platform_onset, Platform_offset]`` times of every
        platform occupancy bout in the session (AppetitiveAM
        ``*_platformTimestamps.csv``). Only used if ``use_platform_baseline``.
    use_platform_baseline : bool, optional
        If True (AppetitiveAM Abort/Reject trials), the baseline is the window
        of duration ``baseline_end - baseline_start`` ending at the trial's
        ``Platform_offset``, taken from the platform bout that ends at that
        offset. Trials with no such bout, or a bout shorter than the baseline
        duration, are skipped. Overrides ``use_nonAM_baseline``.

    Returns
    -------
    list
        One entry per retained trial:
        ``[[trial_id (``TrialIndex`` if the key file has it, else ``TrialID``), amdepth_dB, trial_onset, trial_offset, resp_latency,
        reminder_flag, baseline_spoutOffset_Hz, response_spoutOffset_Hz,
        baseline_spoutOnset_Hz, response_spoutOnset_Hz, spoutreturn_latency,
        trough_latency, pellet_latency],
        dff_signal, baseline_signal]``
        where ``amdepth_dB`` is the AM depth converted to dB (or ``-40`` as
        a sentinel for zero/no AM depth; AppetitiveAM ``Depth`` is already in
        dB and is used as is), and ``dff_signal``/``baseline_signal``
        are 1-D numpy arrays of the extracted trial/baseline windows. The
        spout Hz fields are ``NaN`` when ``SpoutOffset_times``/``SpoutOnset_times``
        columns are absent from ``key_times_df`` (e.g. 1IFC/Passive sessions,
        or sessions not yet run through
        :func:`helpers.recalculate_ePsych_responseLatency.recalculate_ePsych_responseLatency`).
    """
    ret_list = list()
    # There are inconsistencies between the Aversive and Appetitive paradigm in the column naming.
    # Make all lower case here
    key_times_df.columns = key_times_df.columns.str.lower()

    # SpoutOffset_times/SpoutOnset_times only exist if recalculate_ePsych_responseLatency has been
    # run on this session's trialInfo.csv (and that function skips passive sessions), so guard on
    # column presence rather than assuming the columns are always there.
    has_spout_offset_col = 'spoutoffset_times' in key_times_df.columns
    has_spout_onset_col = 'spoutonset_times' in key_times_df.columns
    has_spout_return_col = 'spoutreturn_latency' in key_times_df.columns
    has_trough_onset_col = 'trough_onset' in key_times_df.columns
    has_pellet_onset_col = 'pellet_onset' in key_times_df.columns

    for _, cur_trial in key_times_df.iterrows():
        # Use response time to get at the reward delivery
        if ms_latency_values:
            cur_trial.loc[cur_trial.keys().str.contains('resplatency')] /= 1000

        # Only include trials with higher than a specified response time
        # If response_latency_filter == 0, the first if-statement is redundant, but implement it just in case
        if response_latency_filter > 0:
            if cur_trial[cur_trial.keys().str.contains('resplatency')].iloc[0] < response_latency_filter:
                continue

        trial_onset = cur_trial['trial_onset']

        if align_event_col is not None:
            # Explicit event timestamp; response_time is its offset from trial onset
            align_time = cur_trial[align_event_col.lower()]
            if np.isnan(align_time):
                continue
            if use_nonAM_baseline and not use_platform_baseline and np.isnan(trial_onset):
                continue
            response_time = align_time - trial_onset
            cur_resptime = response_time
        elif align_to_response:
            response_time = cur_trial[cur_trial.keys().str.contains('resplatency')].iloc[0]
            # Real RespLatency (NaN if none), kept before the Miss (no shock) placeholder below, which is
            # not a real spout offset
            cur_resptime = response_time

            # Treat Miss (no shock) as special cases here.
            # For interesting comparison with response trials, align with the end of the AM if there is no latency value
            #   (i.e., potential Miss (attempt))
            if np.isnan(response_time) and trial_type in NO_RESPONSE_TRIAL_TYPES:
                response_time = 1
        else:
            response_time = 0
            cur_resptime = np.nan  # Trial-aligned: no response window, so nothing to exclude

        if align_event_col is None:
            if np.isnan(trial_onset):
                continue
            align_time = trial_onset + response_time

        _signal_start = (align_time + signal_start_for_zscore)
        _signal_end = (align_time + signal_end_for_zscore)
        signal_around_trial = processed_signal[
            (processed_signal['Time'] >= _signal_start) &
            (processed_signal['Time'] < _signal_end)]

        # 405 fit-removed signal
        if subtract_405:
            sig_column = 'Ch465_dff'
        else:
            sig_column = 'Ch465_mV'

        # z-score it
        if use_platform_baseline:
            # Quiet period on the platform just before the animal leaves it
            baseline_dur = baseline_end_for_zscore - baseline_start_for_zscore
            platform_offset = cur_trial['platform_offset']
            if platform_bouts is None or np.isnan(platform_offset):
                continue
            # The bout that ends at this trial's Platform_offset (csv timestamps are rounded to 6 decimals)
            bout_idx = np.flatnonzero(np.isclose(platform_bouts[:, 1], platform_offset, atol=1e-4, rtol=0))
            if len(bout_idx) == 0:
                continue
            bout_onset = platform_bouts[bout_idx[0], 0]
            # Small tolerance so a bout equal to the baseline duration isn't lost to rounding
            if (platform_offset - bout_onset) < baseline_dur - 1e-4:
                continue
            _baseline_start = platform_offset - baseline_dur
            _baseline_end = platform_offset
        elif use_nonAM_baseline:
            # Use baseline before sound onset (even when aligned by response time)
            _baseline_start = (trial_onset + baseline_start_for_zscore)
            _baseline_end = (trial_onset + baseline_end_for_zscore)
        else:
            # Use baseline just before response
            _baseline_start = (align_time + baseline_start_for_zscore)
            _baseline_end = (align_time + baseline_end_for_zscore)

        baseline_signal = processed_signal[
            (processed_signal['Time'] >= _baseline_start) &
            (processed_signal['Time'] < _baseline_end)][
            sig_column].values

        # AUC/response window, same alignment point as the signal window, used below to
        # compute spout event rates over the same window later used for AUC/peak measurement
        _auc_start = (align_time + auc_start_for_zscore)
        _auc_end = (align_time + auc_end_for_zscore)

        # Parse this trial's SpoutOffset_times/SpoutOnset_times (semicolon-joined strings written
        # by helpers.recalculate_ePsych_responseLatency) into arrays. An empty window comes back
        # from pandas as NaN (float), not an empty string, so that's guarded explicitly too.
        if has_spout_offset_col:
            raw_spout_offsets = cur_trial['spoutoffset_times']
            if isinstance(raw_spout_offsets, str) and raw_spout_offsets:
                cur_spout_offsets = np.array([float(t) for t in raw_spout_offsets.split(';')])
            else:
                cur_spout_offsets = np.array([])
            baseline_spoutOffset_Hz = _spout_rate_in_window(cur_spout_offsets, _baseline_start, _baseline_end)

            # Exclude the spout offset that produced RespLatency itself (Hit/FA/CR trials): it sits at
            # cur_trial_onset + cur_resptime, which coincides with this window's start when
            # auc_start_for_zscore is 0, so it would otherwise be re-counted as a "new" response event.
            # Matched by value/tolerance rather than by re-deriving the window boundary, since the
            # boundary is itself computed via a different chain of floating-point ops and isn't
            # guaranteed to land bit-identical to the source timestamp.
            # Only applies to response-aligned windows (cur_resptime is NaN otherwise, so nothing matches).
            trigger_offset_abs = trial_onset + cur_resptime
            cur_spout_offsets_excl_trigger = cur_spout_offsets[
                ~np.isclose(cur_spout_offsets, trigger_offset_abs, atol=TRIGGER_OFFSET_MATCH_TOL, rtol=0)]

            response_spoutOffset_Hz = _spout_rate_in_window(cur_spout_offsets_excl_trigger, _auc_start, _auc_end)
        else:
            baseline_spoutOffset_Hz = np.nan
            response_spoutOffset_Hz = np.nan

        if has_spout_onset_col:
            raw_spout_onsets = cur_trial['spoutonset_times']
            if isinstance(raw_spout_onsets, str) and raw_spout_onsets:
                cur_spout_onsets = np.array([float(t) for t in raw_spout_onsets.split(';')])
            else:
                cur_spout_onsets = np.array([])
            baseline_spoutOnset_Hz = _spout_rate_in_window(cur_spout_onsets, _baseline_start, _baseline_end)
            response_spoutOnset_Hz = _spout_rate_in_window(cur_spout_onsets, _auc_start, _auc_end)
        else:
            baseline_spoutOnset_Hz = np.nan
            response_spoutOnset_Hz = np.nan

        # # Truncate signal at response
        # if truncate_at_responseTime:
        #     response_time = cur_trial[cur_trial.keys().str.contains('resplatency')].iloc[0] / 1000
        #     signal_around_trial[signal_around_trial['Time'] >= (cur_trial['trial_onset'] + response_time)] = np.NaN
        #
        # baseline_mean = np.nanmean(baseline_signal)
        # baseline_std = np.nanstd(baseline_signal)

        dff_signal = signal_around_trial[sig_column].values

        # Truncate to exact expected length based on time window and sampling rate
        # This corrects for slight variations in snippet length due to downsampling
        if recording_fs is not None:
            expected_length = int((signal_end_for_zscore - signal_start_for_zscore) * recording_fs)
            expected_baseline_length = int((baseline_end_for_zscore - baseline_start_for_zscore) * recording_fs)
            # Just truncate if too long (avoids resampling artifacts)
            if len(dff_signal) > expected_length:
                dff_signal = dff_signal[:expected_length]
            if len(baseline_signal) > expected_baseline_length:
                baseline_signal = baseline_signal[:expected_baseline_length]

        # dff_zscore = (signal_around_trial[sig_column].values - baseline_mean) / baseline_std

        # Trial parameters will be under index 0, signal will always be index 1
        # Convert amdepth to dB and round
        depth_keys = cur_trial.keys().str.contains('amdepth')
        if depth_keys.any():
            cur_amdepth = cur_trial[depth_keys].iloc[0]
            if cur_amdepth > 0:
                cur_amdepth = np.round(20 * np.log10(cur_amdepth), 1)
            else:
                # 0% AM depth (no modulation) has no real dB value (log10(0) is undefined);
                # -40 dB is used as an arbitrary sentinel low enough to sort/plot before real depths
                cur_amdepth = -40
        else:
            # AppetitiveAM key files call this column 'Depth' rather than 'AMdepth',
            # and it is already in dB re 100% AM (0 = fully modulated)
            cur_amdepth = np.round(cur_trial['depth'], 1)
        # NaN if the column is absent (older/passive sessions) or the animal did not return to the spout
        if has_spout_return_col:
            cur_spoutreturn_latency = cur_trial['spoutreturn_latency']
        else:
            cur_spoutreturn_latency = np.nan

        # Time from sound onset to trough (reward port) onset, in seconds. NaN if the column is absent
        # (non-AppetitiveAM), no reward was collected (NaN Trough_onset), or trial_onset is NaN (aborts)
        if has_trough_onset_col:
            cur_troughlatency = cur_trial['trough_onset'] - trial_onset
        else:
            cur_troughlatency = np.nan

        # Time from trial onset to pellet delivery, in seconds. For catch trials (Reject/False alarm) trial_onset
        # is the would-be sound onset. NaN if the column is absent (older key files), no pellet was delivered,
        # or trial_onset is NaN (aborts)
        if has_pellet_onset_col:
            cur_pelletlatency = cur_trial['pellet_onset'] - trial_onset
        else:
            cur_pelletlatency = np.nan

        # AppetitiveAM key files: 'TrialID' is not informative; 'TrialIndex' identifies the trial.
        # Fall back to 'trialid' for other paradigms / older key files lacking 'TrialIndex'.
        cur_trial_id = cur_trial['trialindex'] if 'trialindex' in cur_trial.index else cur_trial['trialid']

        ret_list.append([[cur_trial_id,
                          cur_amdepth,
                          trial_onset,
                          cur_trial['trial_offset'],
                          cur_trial[cur_trial.keys().str.contains('resplatency')].iloc[0],
                          cur_trial[cur_trial.keys().str.contains('reminder')].iloc[0],
                          baseline_spoutOffset_Hz,
                          response_spoutOffset_Hz,
                          baseline_spoutOnset_Hz,
                          response_spoutOnset_Hz,
                          cur_spoutreturn_latency,
                          cur_troughlatency,
                          cur_pelletlatency],
                         dff_signal, baseline_signal])
    return ret_list



def __get_trialID_zscore(trial_type_dict):
    """Z-score each trial's dF/F signal against its own baseline window.

    For every trial type and every trial within it, computes
    ``(dff_signal - baseline_mean) / baseline_std`` using
    ``ddof=1`` for the baseline standard deviation.

    Parameters
    ----------
    trial_type_dict : dict
        Mapping of trial-type name to a dict with (at least) ``'dff_signal'``
        (list of 1-D arrays) and ``'dff_baseline'`` (list of 1-D arrays),
        as produced by :func:`run_zscore_extraction`.

    Returns
    -------
    dict
        Deep copy of ``trial_type_dict`` with a ``'zscore'`` key added to
        each trial type's dict, containing the list of per-trial z-scored
        signals.

    Notes
    -----
    A trial baseline window with a single sample yields ``ddof=1`` standard
    deviation of ``NaN``, which silently propagates into that trial's
    z-score without a warning.
    """
    ret_dict = deepcopy(trial_type_dict)
    for trial_type_key in trial_type_dict.keys():
        allTrial_dff_signal = trial_type_dict[trial_type_key]['dff_signal']
        allTrial_dff_baseline = trial_type_dict[trial_type_key]['dff_baseline']

        dff_zscore_list = list()
        for trial_idx, trial_signal in enumerate(allTrial_dff_signal):
            trial_baseline = allTrial_dff_baseline[trial_idx]

            # z-score it
            baseline_mean = np.nanmean(trial_baseline)
            baseline_std = np.nanstd(trial_baseline, ddof=1)

            dff_zscore = (trial_signal - baseline_mean) / baseline_std
            dff_zscore_list.append(dff_zscore)

        ret_dict[trial_type_key].update({'zscore': dff_zscore_list})

    return ret_dict


def run_zscore_extraction(input_list):
    """Extract, z-score, and (per the switchboard) plot/measure trial-aligned photometry signals for a session batch.

    For each recording path: preprocesses/loads its key files, determines
    the behavioral paradigm (1IFC vs. AversiveAM), loads and optionally
    downsamples the continuous dF/F signal, then for every relevant trial
    type calls :func:`__get_trialID_dff_signal` to slice per-trial windows.
    After all recordings are processed, trial signals are truncated to a
    common length (excluding outlier-length trials beyond
    ``recording_fs / 2`` samples from the median), z-scored via
    :func:`__get_trialID_zscore`, and then — depending on
    ``SETTINGS_DICT['PIPELINE_SWITCHBOARD']`` flags — plotted and/or measured
    via functions from :mod:`helpers.plotting_and_measurements_helpers`.

    Parameters
    ----------
    input_list : tuple of (list of str, dict)
        Packed positional argument (single-argument convention for
        ``multiprocessing.Pool.map`` compatibility): ``(session_date_paths,
        SETTINGS_DICT)``.

        session_date_paths : list of str
            Recording paths for one (subject, date) unit of work.
        SETTINGS_DICT : dict
            Pipeline settings. Reads (among others) ``'SIGNAL_START_END'``,
            ``'BASELINE_START_END'``, ``'AUC_START_END'``, ``'SUBTRACT_405'``,
            ``'TARGET_ONSET_OFFSET'``, ``'ANALYSIS_ID'``, ``'OUTPUT_PATH'``,
            ``'OUTPUT_PLOTS_PATH'``, ``'RESPONSE_LATENCY_FILTER'``,
            ``'DOWNSAMPLE_RATE'``, ``'MS_LATENCY_VALUES'``,
            ``'USE_NONAM_BASELINE'``, ``'TRIAL_OR_RESPONSE_ALIGNED'``,
            ``'EXPERIMENT_TYPE'``, ``'SAMPLING_RATE'``, and
            ``'PIPELINE_SWITCHBOARD'`` (gates plotting/measurement/JSON output).

    Returns
    -------
    None
        Side effects only: prints progress, and (depending on the
        switchboard) writes plots, measurement CSVs, and/or the updated
        sessionData JSON to disk.

    Raises
    ------
    UserWarning
        If ``session_date_paths`` is empty.
    """
    (session_date_paths, settings_dict) = input_list

    # Load globals
    signal_start_end = settings_dict['SIGNAL_START_END']
    baseline_start_end = settings_dict['BASELINE_START_END']
    auc_start_end = settings_dict['AUC_START_END']

    subtract_405 = settings_dict['SUBTRACT_405']

    target_onset_offset = settings_dict['TARGET_ONSET_OFFSET']

    analysis_id = settings_dict['ANALYSIS_ID']

    output_path = settings_dict['OUTPUT_PATH']
    output_plots_path = settings_dict['OUTPUT_PLOTS_PATH']

    response_latency_filter = settings_dict['RESPONSE_LATENCY_FILTER']

    downsample_fs = settings_dict['DOWNSAMPLE_RATE']

    ms_latency_values = settings_dict['MS_LATENCY_VALUES']

    use_nonAM_baseline = settings_dict['USE_NONAM_BASELINE']

    # For data compactness when saving csvs and json files
    _precision_decimals = 3

    # Plot colors and some parameters
    passivePre_color = 'black'
    passivePost_color = 'darkgray'
    all_hit_color = '#0F52BA'
    hit_color = '#60B2E5'
    fa_color = '#F0A202'
    miss_color = '#C84630'

    # Specific to Aversive paradigm
    hitShock_color = hit_color
    hitNoShock_color = hit_color
    missShock_color = miss_color
    missNoShock_color = miss_color

    # Specific to 1IFC
    reject_color = '#2B4570'

    # Trial-aligned: aligned to trial onset (Sound_onset for AppetitiveAM)
    # Response-aligned: aligned to spout offset triggering outcome (aversive) OR reward trigger (1IFC)
    #   OR Platform_offset (AppetitiveAM)
    # Reward-aligned (AppetitiveAM only): aligned to Trough_onset
    # Pellet-aligned (any paradigm whose trialInfo has Pellet_onset): aligned to Pellet_onset
    t_or_r_align = settings_dict['TRIAL_OR_RESPONSE_ALIGNED']

    if t_or_r_align == 'trial_aligned':
        align_to_response = False
    else:
        align_to_response = True

    trial_type_dict = dict()
    recording_fs = 0
    subj_date = ''
    t0 = tic()

    if len(session_date_paths) == 0:
        raise UserWarning('No key files were found. Please check your paths.')

    for recording_path in session_date_paths:
        subj_date, info_key_times, platform_key_times, trial_types, cur_sessionData = \
            preprocess_files(recording_path, settings_dict)

        if info_key_times is None:  # If preprocessing can't find files, skip
            print((recording_path + ': No info file was found\n'), end='', flush=True)
            continue

        # Reset this here, because passive files will change this to 0
        response_latency_filter = settings_dict['RESPONSE_LATENCY_FILTER']

        # Determine experiment type
        if '1ifc' in recording_path.lower() or '1ifc' in settings_dict['EXPERIMENT_TYPE'].lower():
            paradigm_type = '1IFC'
        elif ('aversive' in recording_path.lower() or 'passive' in recording_path.lower()
              or 'aversiveam' in settings_dict['EXPERIMENT_TYPE'].lower()):
            paradigm_type = 'AversiveAM'
        elif 'appetitive' in recording_path.lower() or 'appetitive' in settings_dict['EXPERIMENT_TYPE'].lower():
            paradigm_type = 'AppetitiveAM'
        else:
            print('Behavioral experiment type not recognized... ', end='', flush=True)
            continue

        # Load signal
        processed_signal = pd.read_csv(recording_path)

        # If not set, approximate sampling rate
        if settings_dict['SAMPLING_RATE'] is None:
            # Find the average distance between points, which approximates TDT sampling rate
            recording_fs = 1 / np.mean(np.diff(processed_signal['Time']))
            if recording_fs == 0:
                print('Something weird with' + recording_path + 'sampling frequency estimation. Check key file.', end='', flush=True)
                continue
        else:
            recording_fs = settings_dict['SAMPLING_RATE']

        downsample_q = int(recording_fs // downsample_fs) if downsample_fs is not None else 1
        if downsample_q > 1:
            downsampled_data = {}
            for col in processed_signal.columns:
                if col == 'Time':
                    # Keep original time points (every Nth sample)
                    downsampled_data[col] = processed_signal[col].values[::downsample_q]
                else:
                    # Use zero_phase=True to avoid time shift in signal data
                    downsampled_data[col] = decimate(processed_signal[col].values, downsample_q, zero_phase=True)

            processed_signal = pd.DataFrame(downsampled_data)
            recording_fs = downsample_fs
        elif downsample_fs is not None:
            # Some sessions are acquired (or exported) at or barely above DOWNSAMPLE_RATE.
            # Decimating those is impossible (q would be 0 or 1), so keep the signal as is.
            print(('Sampling rate of ' + recording_path + ' (' + str(np.round(recording_fs, 2))
                   + ' Hz) is at or below DOWNSAMPLE_RATE (' + str(downsample_fs)
                   + ' Hz). Skipping downsampling for this session.\n'), end='', flush=True)

        platform_bouts = None
        if paradigm_type == 'AppetitiveAM' and platform_key_times is not None:
            platform_bouts = platform_key_times[['Platform_onset', 'Platform_offset']].values.astype(float)

        for trial_type in trial_types:
            cur_trial_align_to_response = align_to_response  # Will be changed temporarily for passive sessions
            cur_align_event_col = None  # Only set for AppetitiveAM response/reward alignment
            if paradigm_type == '1IFC':
                if trial_type == 'Hit':
                    cur_key_times = info_key_times[(info_key_times['Hit'] == 1)]
                elif trial_type == 'Miss':
                    cur_key_times = info_key_times[(info_key_times['Miss'] == 1)]
                elif trial_type == 'Reject':
                    cur_key_times = info_key_times[(info_key_times['CR'] == 1)]
                elif trial_type == 'False alarm':
                    cur_key_times = info_key_times[(info_key_times['FA'] == 1)]
                else:  # Passive
                    # Sometimes responses can be recorded in passive sessions if the spout override is interrupted during a trial
                    # Ensure trial onset is used always by turning this flag off
                    cur_trial_align_to_response = False
                    cur_key_times = info_key_times[(info_key_times['TrialType'] == 0)]
                    # Keep track of trial number and onset time too
            elif paradigm_type == 'AversiveAM':
                # Reminder trials are intentionally kept here (not filtered out) so they fall
                # into whichever bucket their own Hit/Miss/FA/ShockFlag values put them in; a
                # 'Reminder' flag is carried through per-trial in __get_trialID_dff_signal so
                # they can still be identified/filtered downstream.
                if trial_type == 'Hit (all)':
                    cur_key_times = info_key_times[
                        (info_key_times['TrialType'] == 0) & (info_key_times['Hit'] == 1)]

                elif trial_type == 'Hit (shock)':
                    cur_key_times = info_key_times[
                        (info_key_times['TrialType'] == 0) & (info_key_times['Hit'] == 1) &
                        (info_key_times['ShockFlag'] == 1)]

                elif trial_type == 'Hit (no shock)':
                    cur_key_times = info_key_times[
                        (info_key_times['TrialType'] == 0) & (info_key_times['Hit'] == 1) &
                        (info_key_times['ShockFlag'] == 0)]

                elif trial_type == 'Miss (shock)':
                    cur_key_times = info_key_times[
                        (info_key_times['TrialType'] == 0) & (info_key_times['Miss'] == 1) &
                        (info_key_times['ShockFlag'] == 1)]

                elif trial_type == 'Miss (no shock)':
                    cur_key_times = info_key_times[
                        (info_key_times['TrialType'] == 0) & (info_key_times['Miss'] == 1) &
                        (info_key_times['ShockFlag'] == 0)]

                elif trial_type == 'False alarm':
                    cur_key_times = info_key_times[(info_key_times['FA'] == 1)]

                else:  # Passive
                    cur_key_times = info_key_times[(info_key_times['TrialType'] == 0)]
                    response_latency_filter = 0
                    # Sometimes responses can be recorded in passive sessions if the spout override is interrupted during a trial
                    # Ensure trial onset is used always by turning this flag off
                    cur_trial_align_to_response = False
            elif paradigm_type == 'AppetitiveAM':
                # Reminder trials are intentionally kept here (not filtered out) so they fall
                # into whichever bucket their own Hit/Miss/FA values put them in; a
                # 'Reminder' flag is carried through per-trial in __get_trialID_dff_signal so
                # they can still be identified/filtered downstream.
                if trial_type == 'Hit':
                    cur_key_times = info_key_times[info_key_times['Hit'] == 1]

                elif trial_type == 'Abort':
                    # Abort_AM (aborted after the sound started) is its own type; older key files lack the column
                    cur_key_times = info_key_times[info_key_times['Abort'] == 1]
                    if 'Abort_AM' in cur_key_times.columns:
                        cur_key_times = cur_key_times[cur_key_times['Abort_AM'] != 1]

                elif trial_type == 'Abort_AM':
                    if 'Abort_AM' in info_key_times.columns:
                        cur_key_times = info_key_times[info_key_times['Abort_AM'] == 1]
                    else:
                        cur_key_times = info_key_times.iloc[0:0]

                elif trial_type == 'Miss':
                    cur_key_times = info_key_times[info_key_times['Miss'] == 1]

                elif trial_type == 'Reject':
                    cur_key_times = info_key_times[info_key_times['CR'] == 1]

                elif trial_type == 'False alarm':
                    cur_key_times = info_key_times[info_key_times['FA'] == 1]

                else:  # Passive
                    cur_key_times = info_key_times[(info_key_times['TrialType'] == 0)]
                    response_latency_filter = 0
                    # Sometimes responses can be recorded in passive sessions if the spout override is interrupted during a trial
                    # Ensure trial onset is used always by turning this flag off
                    cur_trial_align_to_response = False

                # AppetitiveAM key files have no Trial_onset/Trial_offset; the trial starts with the sound.
                # Work on a copy so the shared info_key_times is not modified.
                cur_key_times = cur_key_times.copy()
                cur_key_times['Trial_onset'] = cur_key_times['Sound_onset']
                cur_key_times['Trial_offset'] = cur_key_times['Sound_offset']
                if trial_type in CATCH_TRIAL_TYPES:
                    # Correct rejects and false alarms are catch trials: the sound "would have" played but doesn't,
                    # so Sound_onset is NaN. Use the time it would have appeared: Trial_start in newer key files,
                    # platform entry + stimulus delay (ms) in older ones.
                    if 'Trial_start' in cur_key_times.columns:
                        would_be_onset = cur_key_times['Trial_start']
                    else:
                        would_be_onset = cur_key_times['Platform_onset'] + cur_key_times['StimDelay'] / 1000
                    cur_key_times['Trial_onset'] = cur_key_times['Sound_onset'].fillna(would_be_onset)
                    cur_key_times['Trial_offset'] = cur_key_times['Sound_offset'].fillna(
                        cur_key_times['Trial_onset'] + cur_key_times['StimDur'] / 1000)
                if cur_trial_align_to_response:
                    cur_align_event_col = APPETITIVE_ALIGN_EVENT_COLS[t_or_r_align]
            else:
                print('Experiment type not recognized. Exiting.', flush=True)
                return

            # Event-column alignments (e.g. pellet_aligned) apply to any paradigm with that trialInfo column
            if cur_trial_align_to_response and t_or_r_align in EVENT_ALIGN_COLS:
                cur_align_event_col = EVENT_ALIGN_COLS[t_or_r_align]

            if cur_align_event_col is not None and cur_align_event_col not in cur_key_times.columns:
                print((recording_path + ': ' + cur_align_event_col + ' column not found in trialInfo; skipping '
                       + t_or_r_align + ' for ' + trial_type + '\n'), end='', flush=True)
                cur_key_times = cur_key_times.iloc[0:0]

            cur_signals = __get_trialID_dff_signal(processed_signal, cur_key_times, trial_type,
                                                   signal_start_for_zscore=signal_start_end[0],
                                                   signal_end_for_zscore=signal_start_end[1],
                                                   baseline_start_for_zscore=baseline_start_end[0],
                                                   baseline_end_for_zscore=baseline_start_end[1],
                                                   auc_start_for_zscore=auc_start_end[0],
                                                   auc_end_for_zscore=auc_start_end[1],
                                                   response_latency_filter=response_latency_filter,
                                                   align_to_response=cur_trial_align_to_response,
                                                   use_nonAM_baseline=use_nonAM_baseline,
                                                   subtract_405=subtract_405,
                                                   ms_latency_values=ms_latency_values,
                                                   recording_fs=recording_fs,
                                                   align_event_col=cur_align_event_col,
                                                   platform_bouts=platform_bouts,
                                                   use_platform_baseline=(paradigm_type == 'AppetitiveAM' and
                                                                          trial_type in PLATFORM_BASELINE_TRIAL_TYPES))

            trial_type_dict.update({trial_type: {'info': [x[0] for x in cur_signals],
                                                 'dff_signal': [x[1] for x in cur_signals],
                                                 'dff_baseline': [x[2] for x in cur_signals]}})
    toc(t0)

    # Uniformize lengths and exclude truncated signals by more than half sampling rate points
    # The median length should be the target
    tolerance = recording_fs / 2
    sig_lengths = []
    print('Uniformizing signal lengths for plotting... ', end='', flush=True)
    t0 = tic()
    for trial_type_key in trial_type_dict.keys():
        sig_lengths.extend([len(x) for x in trial_type_dict[trial_type_key]['dff_signal']])
    median_length = np.median(sig_lengths)

    sig_lengths = []
    for trial_type_key in trial_type_dict.keys():
        good_indices: list[int] = [idx for
                                   idx, x in enumerate(trial_type_dict[trial_type_key]['dff_signal']) if
                                   (len(x) > (median_length - tolerance)) and
                                   (len(x) < (median_length + 100))]

        trial_type_dict[trial_type_key]['info'] = [trial_type_dict[trial_type_key]['info'][x] for x in good_indices]
        trial_type_dict[trial_type_key]['dff_signal'] = [trial_type_dict[trial_type_key]['dff_signal'][x] for x in
                                                         good_indices]
        trial_type_dict[trial_type_key]['dff_baseline'] = [trial_type_dict[trial_type_key]['dff_baseline'][x] for x in
                                                           good_indices]

        sig_lengths.extend([len(x) for x in trial_type_dict[trial_type_key]['dff_signal']])

    # Check if there are any signals present
    if len(sig_lengths) == 0:
        print('No signals found. Tip: did you set the response latency filter properly?', flush=True)
        return

    # Now uniformize lengths
    min_length = np.min(sig_lengths)
    for trial_type_key in trial_type_dict.keys():
        trial_type_dict[trial_type_key]['dff_signal'] = [np.array(x[0:int(min_length)]) for
                                                         x in trial_type_dict[trial_type_key]['dff_signal']]

    toc(t0)

    # Extract Z-score
    trial_type_dict = __get_trialID_zscore(trial_type_dict)

    # Select specific AMs
    ams_to_analyze = None  # or None for all

    ###### PLOTTING AND MEASUREMENTS START HERE ######
    if settings_dict['PIPELINE_SWITCHBOARD']['plot_trial_zscores']:
        print('Plotting summary trial z-scores... ', end='', flush=True)
        t0 = tic()
        plot_FP_trial_zscore_summary(trial_type_dict, align_to_response, subj_date,
                                     output_plots_path, target_onset_offset[0], target_onset_offset[1],
                                     paradigm_type, response_latency_filter,
                                     signal_start_end[0], signal_start_end[1],
                                     ams_to_analyze, _precision_decimals,
                                     all_hit_color, hitShock_color, hitNoShock_color, miss_color, missShock_color,
                                     missNoShock_color, fa_color, reject_color, passivePre_color, passivePost_color,
                                     alignment=t_or_r_align)
        toc(t0)

    # Plot responses split by AM depth
    if settings_dict['PIPELINE_SWITCHBOARD']['plot_AMDepth_zscores']:
        print('Plotting z-scores by AM depth... ', end='', flush=True)
        t0 = tic()
        plot_FP_trial_zscore_byAMdepth(trial_type_dict, align_to_response, subj_date,
                                       output_plots_path, target_onset_offset[0], target_onset_offset[1],
                                       paradigm_type, response_latency_filter, signal_start_end[0], signal_start_end[1],
                                       ams_to_analyze, _precision_decimals, alignment=t_or_r_align)
        toc(t0)

    if settings_dict['PIPELINE_SWITCHBOARD']['extract_trial_zscores']:
        print('Extracting trial-by-trial z-scores... ', end='', flush=True)
        t0 = tic()
        output_sessionData_json = settings_dict['PIPELINE_SWITCHBOARD']['output_sessionData_json']
        measure_signals_and_save(trial_type_dict, cur_sessionData, analysis_id, t_or_r_align, subj_date,
                                 output_plots_path,
                                 baseline_start_end[0], baseline_start_end[1],
                                 signal_start_end[0], signal_start_end[1],
                                 auc_start_end[0], auc_start_end[1],
                                 min_length, ams_to_analyze, _precision_decimals,
                                 output_path, output_sessionData_json)
        toc(t0)


# ──────────────────────────────────────────────────────────────────────────────
# DRAFT CODE: extinction / pump-triggered spout-off pipeline.
# Not fully validated — see the "Notes" section of the docstring below for
# known bugs. Treat this function and everything it calls as a work in progress.
# ──────────────────────────────────────────────────────────────────────────────
def run_zscore_extraction_pumpTriggered_spoutOff(input_list):
    """Extract z-scored photometry signals triggered by spout offset during pump zero-flow windows.

    Intended for the Aversive-AM "extinction" paradigm: for each recording,
    locates windows where ``PumpRate`` is 0 across consecutive trials, finds
    the first spout-offset event within each such window, and extracts a
    dF/F/baseline signal snippet aligned to that spout-offset time (analogous
    to :func:`run_zscore_extraction`, but triggered by pump/spout events
    rather than trial onset/response). Follows with the same
    length-uniformization, z-scoring, and (switchboard-gated)
    plotting/measurement steps as :func:`run_zscore_extraction`.

    Parameters
    ----------
    input_list : tuple of (list of str, dict)
        Packed positional argument: ``(session_date_paths, SETTINGS_DICT)``.
        See :func:`run_zscore_extraction` for the shared settings keys; this
        function additionally requires ``info_key_times`` to contain a
        ``'PumpRate'`` column and a corresponding ``spoutTimestamps.csv`` to
        exist for the recording (via ``preprocess_files``).

    Returns
    -------
    None
        Side effects only, mirroring :func:`run_zscore_extraction`.

    Raises
    ------
    UserWarning
        If ``session_date_paths`` is empty.

    Notes
    -----
    This function is now called from
    :func:`helpers.run_FP_pipeline.run_pipeline`'s extinction/pump-triggered
    switchboard branch, but it still contains unresolved latent bugs:
    ``info_key_times[trial_idx, 'Trial_onset']``-style tuple indexing on a
    DataFrame is invalid pandas usage, and ``relevant_spoutOffset =
    spout_offsets[mask][0]`` reduces to a scalar before the subsequent
    ``len(relevant_spoutOffset) == 0`` check, which would raise
    ``TypeError`` on a numpy scalar. Its downstream call to
    :func:`~helpers.plotting_and_measurements_helpers.measure_extinction_spoutOffset_signals_and_save`
    also passes one fewer positional argument than that function requires.
    These have not been fixed.
    """
    (session_date_paths, SETTINGS_DICT) = input_list

    # Load globals
    signal_start_end = SETTINGS_DICT['SIGNAL_START_END']
    baseline_start_end = SETTINGS_DICT['BASELINE_START_END']
    auc_start_end = SETTINGS_DICT['AUC_START_END']

    subtract_405 = SETTINGS_DICT['SUBTRACT_405']

    analysis_id = SETTINGS_DICT['ANALYSIS_ID']

    output_path = SETTINGS_DICT['OUTPUT_PATH']

    output_plots_path = SETTINGS_DICT['OUTPUT_PLOTS_PATH']

    downsample_fs = SETTINGS_DICT['DOWNSAMPLE_RATE']

    # For data compactness when saving csvs and json files
    _precision_decimals = 3

    # Plot colors and some parameters
    cur_color = 'black'

    trial_type_dict = dict()
    sampling_frequency = 0
    subj_date = ''
    print('Loading and z-scoring signals... ', end='', flush=True)
    t0 = tic()

    if len(session_date_paths) == 0:
        raise UserWarning('No key files were found. Please check your paths.')

    for recording_path in session_date_paths:
        subj_date, info_key_times, spout_key_times, trial_types, cur_sessionData = preprocess_files(recording_path, SETTINGS_DICT)
        if info_key_times is None or spout_key_times is None:  # If preprocessing can't find files, skip
            continue

        # Determine experiment type
        if not ('Aversive' in recording_path or 'Passive' in recording_path
              or 'AversiveAM' in SETTINGS_DICT['EXPERIMENT_TYPE']):
            print('This function is only relevant for Aversive AM task. Aborting...', end='', flush=True)
            return

        # Load signal
        processed_signal = pd.read_csv(recording_path)

        # If not set, approximate sampling rate
        if SETTINGS_DICT['SAMPLING_RATE'] is None:
            # Find the most common difference between time points
            # This is more robust than the mean since sessions can contain gaps in time due to artifact removal
            sampling_frequency = 1 / mode(np.diff(processed_signal['Time']))[0]
            if sampling_frequency == 0:
                print('Something weird with' + recording_path + 'sampling frequency estimation. Check key file.',
                      end='', flush=True)
                continue
        else:
            sampling_frequency = SETTINGS_DICT['SAMPLING_RATE']

        # Find first spout offset during a pump 0-flow window
        pump_rate_values = info_key_times['PumpRate'].values
        ## Find switches to 0 flow first
        zero_rate_onset_offset = []
        trial_idx = 0
        while trial_idx < len(pump_rate_values) - 1:
            pump_rate = pump_rate_values[trial_idx]
            if pump_rate == 0:
                # Zero flow block started
                start_onset = info_key_times[trial_idx, 'Trial_onset'].values
                next_trial_idx = trial_idx + 1
                while next_trial_idx < len(pump_rate_values):
                    next_pump_rate = pump_rate_values[next_trial_idx]
                    if next_trial_idx == (len(pump_rate_values) - 1):  # Last trial was 0-flow
                        end_offset = info_key_times[next_trial_idx, 'Trial_offset'].values
                        zero_rate_onset_offset.append((start_onset, end_offset))
                        break
                    elif next_pump_rate == 0:  # Next trial is still 0-flow
                        next_trial_idx += 1
                        continue
                    else:  # 0-flow block ended
                        end_offset = info_key_times[next_trial_idx-1, 'Trial_offset'].values
                        zero_rate_onset_offset.append((start_onset, end_offset))
                        trial_idx = next_trial_idx
                        break
            else:
                trial_idx += 1
                continue

        ## Grab spout offset triggered signals within windows
        cur_signals = []
        spout_offsets = spout_key_times['Spout_offset'].values
        signal_start_for_zscore = signal_start_end[0]
        signal_end_for_zscore = signal_start_end[1]
        baseline_start_for_zscore = baseline_start_end[0]
        baseline_end_for_zscore = baseline_start_end[1]
        for trial_idx, onset_offset in enumerate(zero_rate_onset_offset):
            relevant_spoutOffset_mask = (spout_offsets > onset_offset[0]) & (spout_offsets < onset_offset[1])
            relevant_spoutOffset = spout_offsets[relevant_spoutOffset_mask][0]  # Grab the first one
            if len(relevant_spoutOffset) == 0:  # No spout offsets were found in window (unlikely)
                continue
            response_latency = relevant_spoutOffset - onset_offset[0]
            _signal_start = (relevant_spoutOffset + signal_start_for_zscore)
            _signal_end = (relevant_spoutOffset + signal_end_for_zscore)
            signal_around_trial = processed_signal[
                (processed_signal['Time'] > _signal_start) &
                (processed_signal['Time'] <= _signal_end)]

            # 405 fit-removed signal
            if subtract_405:
                sig_column = 'Ch465_dff'
            else:
                sig_column = 'Ch465_mV'

            # z-score it
            # Use baseline just before response
            _baseline_start = (relevant_spoutOffset + baseline_start_for_zscore)
            _baseline_end = (relevant_spoutOffset + baseline_end_for_zscore)

            baseline_signal = processed_signal[
                (processed_signal['Time'] > _baseline_start) &
                (processed_signal['Time'] <= _baseline_end)][
                sig_column].values

            dff_signal = signal_around_trial[sig_column].values

            # Only decimate when the recording is at least twice the target rate; sessions acquired
            # at or near DOWNSAMPLE_RATE would otherwise give a decimation factor of 0 or 1
            if downsample_fs is not None and int(sampling_frequency // downsample_fs) > 1:
                downsample_q = int(sampling_frequency // downsample_fs)
                try:
                    dff_signal = decimate(dff_signal, downsample_q)
                except ValueError:
                    # If signals are too short this will fail. Remove signal
                    continue

                try:
                    baseline_signal = decimate(baseline_signal, downsample_q)
                except ValueError:
                    # If signals are too short this will fail. Remove signal
                    continue

            cur_signals.append([
                (trial_idx+1, onset_offset[0],onset_offset[1], response_latency), dff_signal, baseline_signal
            ])

        trial_type_dict.update({'Zero_flow': {'info': [x[0] for x in cur_signals],
                                             'dff_signal': [x[1] for x in cur_signals],
                                             'dff_baseline': [x[2] for x in cur_signals]}})
    toc(t0)

    # Update sampling frequency to match the downsampled frequency
    if downsample_fs is not None and sampling_frequency > downsample_fs:
        downsample_q = int(sampling_frequency // downsample_fs)
        try:
            sampling_frequency /= downsample_q
        except ZeroDivisionError:
            print('Something weird with sampling frequency estimation. Check key files', end='',
                  flush=True)
            return

    # Uniformize lengths and exclude truncated signals by more than half sampling rate points
    # The median length should be the target
    tolerance = sampling_frequency / 2
    sig_lengths = []
    print('Uniformizing signal lengths for plotting... ', end='', flush=True)
    t0 = tic()
    for trial_type_key in trial_type_dict.keys():
        sig_lengths.extend([len(x) for x in trial_type_dict[trial_type_key]['dff_signal']])
    median_length = np.median(sig_lengths)

    sig_lengths = []
    for trial_type_key in trial_type_dict.keys():
        good_indices: list[int] = [idx for
                                   idx, x in enumerate(trial_type_dict[trial_type_key]['dff_signal']) if
                                   (len(x) > (median_length - tolerance)) and
                                   (len(x) < (median_length + 100))]

        trial_type_dict[trial_type_key]['info'] = [trial_type_dict[trial_type_key]['info'][x] for x in good_indices]
        trial_type_dict[trial_type_key]['dff_signal'] = [trial_type_dict[trial_type_key]['dff_signal'][x] for x in
                                                         good_indices]
        trial_type_dict[trial_type_key]['dff_baseline'] = [trial_type_dict[trial_type_key]['dff_baseline'][x] for x in
                                                           good_indices]

        sig_lengths.extend([len(x) for x in trial_type_dict[trial_type_key]['dff_signal']])

    # Check if there are any signals present
    if len(sig_lengths) == 0:
        print('No signals found. Tip: did you set the response latency filter properly?', flush=True)
        return

    # Now uniformize lengths
    min_length = np.min(sig_lengths)
    for trial_type_key in trial_type_dict.keys():
        trial_type_dict[trial_type_key]['dff_signal'] = [np.array(x[0:int(min_length)]) for
                                                         x in trial_type_dict[trial_type_key]['dff_signal']]

    toc(t0)

    # Extract Z-score
    trial_type_dict = __get_trialID_zscore(trial_type_dict)

    ###### PLOTTING AND MEASUREMENTS START HERE ######
    # DRAFT CODE: see the module-level draft-code note above run_zscore_extraction_pumpTriggered_spoutOff.
    # Plot responses triggered by turning off the pump (0 mL/min flag)
    if SETTINGS_DICT['PIPELINE_SWITCHBOARD']['plot_extinction_spoutOff_zscores']:
        print('Plotting z-scores by AM depth... ', end='', flush=True)
        t0 = tic()
        plot_FP_extinction_spoutOff_zscores(trial_type_dict, subj_date,
                                            output_plots_path, signal_start_end[0],
                                            signal_start_end[1], _precision_decimals)
        toc(t0)

        if SETTINGS_DICT['PIPELINE_SWITCHBOARD']['extract_extinction_spoutOff_zscores']:
            print('Extracting 0 mL/min-triggered spout offset  z-scores... ', end='', flush=True)
            t0 = tic()
            output_sessionData_json = SETTINGS_DICT['PIPELINE_SWITCHBOARD']['output_sessionData_json']
            measure_extinction_spoutOffset_signals_and_save(
                trial_type_dict, cur_sessionData, analysis_id, subj_date,
                output_plots_path,
                baseline_start_end[0], baseline_start_end[1],
                signal_start_end[0], signal_start_end[1],
                auc_start_end[0], auc_start_end[1],
                min_length, _precision_decimals,
                output_path, output_sessionData_json)

            toc(t0)