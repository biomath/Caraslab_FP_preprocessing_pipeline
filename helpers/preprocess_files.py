"""Loads the key files of a recording and creates/updates the per-session sessionData JSON scaffold."""
from glob import glob
from os.path import basename, sep
import json

from pandas import read_csv

from helpers.write_json import write_json
from helpers.recordings import PASSIVE_TRIAL_TYPES, trial_types as get_trial_types


def load_session_files(recording, settings_dict):
    """Load the trial table and spout (or platform) timestamps of one recording.

    The files are those listed in the recording's metadata (see
    :mod:`helpers.recordings`). Has no dependency on alignment or analysis
    JSON bookkeeping.

    Parameters
    ----------
    recording : dict
        One recording from :func:`helpers.recordings.find_recordings`.
    settings_dict : dict
        Pipeline settings dict (not used; kept for the callers' signature).

    Returns
    -------
    subj_date : str or None
        ``'{subject}_{date}'`` identifier, or ``None`` if the recording
        cannot be analyzed.
    info_key_times : pandas.DataFrame or None
        Contents of its ``*_trialInfo.csv`` file.
    spout_key_times : pandas.DataFrame or None
        Its ``*_spoutTimestamps.csv`` for aversive/extinction sessions (for
        AppetitiveAM sessions, its ``*_platformTimestamps.csv`` instead, or
        ``None`` if absent); ``None`` for passive/1IFC sessions.
    trial_types : list of str or None
        Trial-type labels of this session (see
        :func:`helpers.recordings.trial_types`).
    session_id : str or None
        Name of its ``*_trialInfo.csv`` without the extension.

    Notes
    -----
    Returns the 5-tuple ``(None, None, None, None, None)`` whenever the
    recording's session type is not analyzed or it has no trial table, with
    a printed message; callers must check for this sentinel.
    """
    files = recording['files']
    if recording.get('problem'):
        print(recording['id'] + ': ' + recording['problem'], flush=True)
        return None, None, None, None, None
    trial_types = get_trial_types(recording)
    if trial_types is None:
        print(f'{recording["id"]}: session type {recording["session_type"]!r} of paradigm '
              f'{recording["paradigm"]!r} is not analyzed', flush=True)
        return None, None, None, None, None
    if 'trial_info' not in files:
        print('Key not found for ' + recording['id'], flush=True)
        return None, None, None, None, None

    info_key_times = read_csv(files['trial_info'])
    session_id = basename(files['trial_info'])[:-4]

    spout_key_times = None
    if recording['session_type'] not in PASSIVE_TRIAL_TYPES:
        if 'spout_timestamps' in files:
            spout_key_times = read_csv(files['spout_timestamps'])
        elif 'platform_timestamps' in files:
            # Platform occupancy bouts (Platform_onset/Platform_offset), returned in the spout_key_times slot.
            # Used for the quiet-on-platform baseline of Abort trials.
            spout_key_times = read_csv(files['platform_timestamps'])
        elif recording['paradigm'] == 'AppetitiveAM':
            print('Platform timestamps not found for ' + recording['id'], flush=True)

    return recording['subject'] + '_' + recording['date'], info_key_times, spout_key_times, trial_types, session_id


def preprocess_files(recording, settings_dict):
    """Load a recording's key files and create/update its sessionData JSON scaffold.

    Calls :func:`load_session_files` to load the recording's key files,
    then loads the existing ``{subj_date}_sessionData.json`` (or
    initializes a new one) and records this analysis ID, session, alignment,
    and trial-type entries into it. Optionally writes the updated JSON back
    to disk depending on the pipeline switchboard.

    Parameters
    ----------
    recording : dict
        One recording from :func:`helpers.recordings.find_recordings`;
        forwarded to :func:`load_session_files`.
    settings_dict : dict
        Pipeline settings dict. In addition to the keys required by
        :func:`load_session_files`, must contain ``'JSON_PATH'`` (directory
        holding/receiving the sessionData JSON files), ``'ANALYSIS_ID'``,
        ``'TRIAL_OR_RESPONSE_ALIGNED'`` (must already be resolved to a single
        string by the caller, not a list), and
        ``'PIPELINE_SWITCHBOARD'['output_sessionData_json']`` (bool gating
        whether the JSON is written to disk).

    Returns
    -------
    subj_date : str or None
        See :func:`load_session_files`; ``None`` if key-file resolution failed.
    info_key_times : pandas.DataFrame or None
        See :func:`load_session_files`.
    spout_key_times : pandas.DataFrame or None
        See :func:`load_session_files`.
    trial_types : list of str or None
        See :func:`load_session_files`.
    cur_sessionData : dict or None
        The (possibly newly created) sessionData structure, updated in
        memory with this session/alignment/trial-type bookkeeping; ``None``
        if key-file resolution failed.

    Notes
    -----
    Safe to call more than once for the same recording/alignment (e.g. once
    from :func:`~helpers.extract_FP_trial_zscores.run_zscore_extraction` and
    again from
    :func:`~helpers.extract_FP_trial_zscores.run_zscore_extraction_pumpTriggered_spoutOff`):
    trial types that already have measurement data populated by a prior call
    to :func:`~helpers.plotting_and_measurements_helpers.measure_signals_and_save`
    are left untouched rather than reset to ``{}``.
    """
    subj_date, info_key_times, spout_key_times, trial_types, session_id = \
        load_session_files(recording, settings_dict)

    if subj_date is None:
        return None, None, None, None, None

    json_dir = settings_dict['JSON_PATH']
    analysis_id = settings_dict['ANALYSIS_ID']
    t_or_r_aligned = settings_dict['TRIAL_OR_RESPONSE_ALIGNED']

    json_filenames = glob(json_dir + sep + '*json')
    cur_sessionData_name = json_dir + sep + subj_date + '_sessionData.json'
    cur_sessionData = None
    if cur_sessionData_name in json_filenames:
        try:
            with open(cur_sessionData_name, 'r') as json_file:
                cur_sessionData = json.load(json_file)
        except json.JSONDecodeError as e:
            print('WARNING: ' + cur_sessionData_name + ' is empty or corrupt (' + str(e) +
                  '); starting a fresh sessionData. Previously stored results in that file are lost.')
    if cur_sessionData is None:
        cur_sessionData = {
            'Subject': subj_date.rsplit('_', 1)[0],
            'Date': subj_date.rsplit('_', 1)[1],
            'AnalysisID': {analysis_id: {'Sessions': [], 'Alignment': {}}}
        }

    if analysis_id not in cur_sessionData['AnalysisID']:
        cur_sessionData['AnalysisID'].update({analysis_id: {'Sessions': [], 'Alignment': {}}})

    if session_id not in cur_sessionData['AnalysisID'][analysis_id]['Sessions']:
        cur_sessionData['AnalysisID'][analysis_id]['Sessions'].append(session_id)

    if t_or_r_aligned not in cur_sessionData['AnalysisID'][analysis_id]['Alignment']:
        cur_sessionData['AnalysisID'][analysis_id]['Alignment'].update({t_or_r_aligned: {'Trial type': {}}})

    cur_sessionData['AnalysisID'][analysis_id]['Alignment'][t_or_r_aligned]['Settings'] = settings_dict

    for trial_type in trial_types:
        # Only initialize trial types that aren't already present — this function is
        # called again (e.g. by the extinction/pump-triggered path) after another stage
        # may have already populated real measurement data here via measure_signals_and_save;
        # unconditionally resetting to {} would silently wipe that data out.
        if trial_type not in cur_sessionData['AnalysisID'][analysis_id]['Alignment'][t_or_r_aligned]['Trial type']:
            cur_sessionData['AnalysisID'][analysis_id]['Alignment'][t_or_r_aligned]['Trial type'][trial_type] = {}

    if settings_dict['PIPELINE_SWITCHBOARD']['output_sessionData_json']:
        write_json(cur_sessionData, json_dir,
                   cur_sessionData['Subject'] + '_' + cur_sessionData['Date'] + '_sessionData.json')

    return subj_date, info_key_times, spout_key_times, trial_types, cur_sessionData