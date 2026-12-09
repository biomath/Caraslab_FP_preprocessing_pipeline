"""Thin per-unit-of-work dispatcher that gates z-score extraction based on the pipeline switchboard."""
from os import remove, makedirs
from os.path import sep
from copy import deepcopy
from glob import glob
from datetime import datetime
from multiprocessing import Pool

from helpers.extract_FP_trial_zscores import run_zscore_extraction, run_zscore_extraction_pumpTriggered_spoutOff
from helpers.recordings import find_recordings, from_paths
from helpers.stopwatch import tic, toc
from helpers.write_json import write_json


def _select(recordings, chosen, keep):
    """Recordings whose dF/F path contains (``keep``) or does not contain any of ``chosen`` (str or list)."""
    if isinstance(chosen, str):
        chosen = [chosen]
    elif not isinstance(chosen, list):
        raise UserWarning('No signal files were found. Please check your inclusion/exclusion lists.')
    return [r for r in recordings if any(c in r['files']['dff'] for c in chosen) == keep]


def run_pipeline(input_list):
    """Run one (subject, date, alignment) unit of the pipeline, as gated by the settings switchboard.

    Intended to be called once per unit of work, either directly or via
    ``multiprocessing.Pool.map`` (hence the single packed-tuple argument).
    Sets ``TRIAL_OR_RESPONSE_ALIGNED`` in a deep-copied settings dict to
    ``run_type`` so downstream functions don't each need to resolve it, then
    calls :func:`~helpers.extract_FP_trial_zscores.run_zscore_extraction`
    if either the ``'extract_trial_zscores'`` or ``'plot_AMDepth_zscores'``
    switchboard flag is set, and
    :func:`~helpers.extract_FP_trial_zscores.run_zscore_extraction_pumpTriggered_spoutOff`
    if either ``'extract_extinction_spoutOff_zscores'`` or
    ``'plot_extinction_spoutOff_zscores'`` is set.

    Parameters
    ----------
    input_list : tuple of (list of dict, dict, str)
        Packed positional argument: ``(session_date_recordings, SETTINGS_DICT,
        run_type)``.

        session_date_recordings : list of dict
            Recordings (see :mod:`helpers.recordings`) of this (subject, date) unit.
        SETTINGS_DICT : dict
            Pipeline settings; must include ``'PIPELINE_SWITCHBOARD'`` (dict
            of boolean flags gating which stages run).
        run_type : str
            Alignment mode for this run (e.g. ``'trial'`` or ``'response'``),
            written into the settings dict as ``'TRIAL_OR_RESPONSE_ALIGNED'``.

    Returns
    -------
    None

    Notes
    -----
    ``run_zscore_extraction_pumpTriggered_spoutOff`` itself still contains
    known latent bugs (invalid tuple-style pandas indexing, a ``len()`` call
    on an already-reduced numpy scalar, version-fragile ``scipy.stats.mode``
    usage — see its own docstring) and its downstream
    ``measure_extinction_spoutOffset_signals_and_save`` call passes one
    fewer positional argument than that function requires. Now that this
    dispatch path is reachable, exercising the extinction/pump-triggered
    switchboard flags will hit those bugs; they have not been fixed here.
    """
    # Gather settings
    _, SETTINGS_DICT, run_type = input_list
    settings_dict = deepcopy(SETTINGS_DICT)          # deep copy to avoid mutating the dictionary

    pipeline_switchboard = settings_dict['PIPELINE_SWITCHBOARD']
    settings_dict['TRIAL_OR_RESPONSE_ALIGNED'] = run_type  # Just so I don't need to update it in all functions

    input_list = (from_paths(input_list[0], settings_dict), settings_dict)  # dF/F paths also accepted

    if pipeline_switchboard['extract_trial_zscores'] or pipeline_switchboard['plot_AMDepth_zscores']:
        run_zscore_extraction(input_list)
    
    # DRAFT CODE: extinction / pump-triggered spout-off pipeline. Not fully
    # validated — see run_zscore_extraction_pumpTriggered_spoutOff's docstring
    # for known bugs. Treat this branch as a work in progress.
    if pipeline_switchboard['extract_extinction_spoutOff_zscores'] or pipeline_switchboard['plot_extinction_spoutOff_zscores']:
        run_zscore_extraction_pumpTriggered_spoutOff(input_list)


def run_full_pipeline(settings_dict):
    """Discover recordings, group them into per-day units, and dispatch :func:`run_pipeline` over all of them.

    This is the notebook-level driver: it finds the recordings with
    :func:`~helpers.recordings.find_recordings` (from their metadata files),
    then for every alignment mode in
    ``settings_dict['TRIAL_OR_RESPONSE_ALIGNED']``, sets up the output
    directories, logs a timestamped snapshot of ``settings_dict``, filters
    recordings per ``SESSIONS_TO_RUN``/``SESSIONS_TO_EXCLUDE`` (parts of the
    dF/F file path), groups recordings with the same subject and date
    together (if ``CONCAT_SAME_DAY``), and finally calls :func:`run_pipeline`
    for each unit — either directly (``DEBUG_RUN``) or in parallel via
    ``multiprocessing.Pool.map``.

    Parameters
    ----------
    settings_dict : dict
        Pipeline settings dict (typically the notebook's ``SETTINGS_DICT``).
        Mutated in place: ``'OUTPUT_PLOTS_PATH'`` is (re)set on it for each
        alignment mode. Must include ``'TRIAL_OR_RESPONSE_ALIGNED'`` (str or
        list), ``'KEYS_PATH'``, ``'SIGNALS_PATH'``, ``'EXPERIMENT_TYPE'``, ``'OUTPUT_PATH'``, ``'ANALYSIS_ID'``,
        ``'SESSIONS_TO_RUN'``, ``'SESSIONS_TO_EXCLUDE'``, ``'CONCAT_SAME_DAY'``,
        ``'DEBUG_RUN'``, and ``'NUMBER_OF_CORES'``.

    Returns
    -------
    None
        Side effects only: creates output directories, writes a
        ``settings_dict_<timestamp>.json`` snapshot per alignment mode,
        clears stale ``*_tempfile_*.csv`` files, prints progress, and runs
        :func:`run_pipeline` over every discovered (subject, date) unit.

    Raises
    ------
    UserWarning
        If no signal files are found under ``settings_dict['SIGNALS_PATH']``
        (either none exist, or the ``SESSIONS_TO_RUN``/``SESSIONS_TO_EXCLUDE``
        filters excluded all of them), or if either filter is set to a value
        that isn't a ``str`` or ``list``.
    """
    if type(settings_dict['TRIAL_OR_RESPONSE_ALIGNED']) == str:
        trial_or_response_aligned = [settings_dict['TRIAL_OR_RESPONSE_ALIGNED'], ]
    else:  # must be list
        assert type(settings_dict['TRIAL_OR_RESPONSE_ALIGNED']) == list, \
            'TRIAL_OR_RESPONSE_ALIGNED must be a string or a list'
        trial_or_response_aligned = settings_dict['TRIAL_OR_RESPONSE_ALIGNED']

    all_recordings = []
    for recording in find_recordings(settings_dict):
        if 'dff' not in recording['files']:
            print(recording['id'] + ': no dF/F trace; skipped', flush=True)
        elif recording['date'] is None:
            print(recording['id'] + ': ' + recording.get('problem', 'no date') + '; skipped', flush=True)
        else:
            all_recordings.append(recording)

    for run_type in trial_or_response_aligned:
        # Start master timer
        t0 = tic()

        # Create output path
        settings_dict['OUTPUT_PLOTS_PATH'] = settings_dict['OUTPUT_PATH'] + sep + 'Aligned signals - ' + \
            settings_dict['ANALYSIS_ID'] + sep + run_type
        makedirs(settings_dict['OUTPUT_PLOTS_PATH'], exist_ok=True)

        # Log the settings dictionary for reference
        write_json(settings_dict, settings_dict['OUTPUT_PLOTS_PATH'],
                   'settings_dict_' + datetime.now().strftime("%m%d%y%H%M%S") + '.json')

        # Create directory for session data json files
        makedirs(settings_dict['OUTPUT_PATH'] + sep + 'JSON files', exist_ok=True)

        # Clear older multiprocessing temp files if they exist
        process_tempfiles = glob(settings_dict['OUTPUT_PATH'] + sep + '*_tempfile_*.csv')
        [remove(f) for f in process_tempfiles]

        recordings = all_recordings
        if settings_dict['SESSIONS_TO_RUN'] is not None:
            recordings = _select(recordings, settings_dict['SESSIONS_TO_RUN'], keep=True)
        if settings_dict['SESSIONS_TO_EXCLUDE'] is not None:
            recordings = _select(recordings, settings_dict['SESSIONS_TO_EXCLUDE'], keep=False)

        if len(recordings) == 0:
            raise UserWarning('No signal files were found. Please check your paths.')

        # Group the recordings of a subject on one day if desired. Otherwise run one recording at a time
        # Generate a list of inputs to be passed to each worker
        input_lists = list()
        cur_date_paths_list = list()
        if settings_dict['CONCAT_SAME_DAY']:
            days = dict()  # in order of first recording
            for recording in recordings:
                days.setdefault((recording['subject'], recording['date']), []).append(recording)
            cur_date_paths_list = list(days.values())
        else:
            cur_date_paths_list = [[recording] for recording in recordings]

        print(f'>>> START {run_type}: signals={len(recordings)}')

        for cur_date_paths in cur_date_paths_list:
            if settings_dict['DEBUG_RUN']:
                run_pipeline((cur_date_paths, settings_dict, run_type))
            else:
                input_lists.append((cur_date_paths, settings_dict, run_type))

        if not settings_dict['DEBUG_RUN']:
            pool = Pool(settings_dict['NUMBER_OF_CORES'])

            # # Feed each worker with all memory paths from one unit
            pool_map_result = pool.map(run_pipeline, input_lists)

            pool.close()

            pool.join()

        toc(t0)
        print(f'<<< END {run_type}: input_lists={len(input_lists)}, '
              f'cur_date_paths_list={len(cur_date_paths_list)}')