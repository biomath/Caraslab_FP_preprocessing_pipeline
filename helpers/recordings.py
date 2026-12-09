"""The recordings to analyze, from their metadata files.

Preprocessing writes one ``<subject>_<block>_metadata.json`` per recording to
``Data/Key files`` (layout in ``preprocessing/tank_io.py``): what the recording
is (subject, date, paradigm, session type) and the path of each of its files,
relative to that folder. The analysis takes recordings from these files
instead of matching file names.

Folders made by the MATLAB pipeline have no metadata files. A dF/F trace that
no metadata file lists gets its metadata from file names, by the rules the
analysis used before (:func:`legacy_recording`); nothing is written to those
folders.

A recording is a dict with the metadata fields, ``files`` holding paths
usable as they are, and ``id`` (``<subject>_<block>``, for messages).
"""
import json
import re
from glob import glob
from os.path import abspath, basename, dirname, join, normcase, normpath, sep

from helpers.date_utils import find_date_in_tag, find_timestamp_in_tag

METADATA_SUFFIX = '_metadata.json'

AVERSIVE_TRIAL_TYPES = ['Hit (all)', 'Hit (shock)', 'Hit (no shock)', 'Miss (shock)', 'Miss (no shock)',
                        'False alarm']
APPETITIVE_TRIAL_TYPES = ['Hit', 'Miss', 'Reject', 'False alarm', 'Abort', 'Abort_AM']
ONE_IFC_TRIAL_TYPES = ['Hit', 'Miss', 'Reject', 'False alarm']

# Trial types of each paradigm's behavioral sessions (session types 'Active' and 'Extinction')
TRIAL_TYPES = {'AversiveAM': AVERSIVE_TRIAL_TYPES, 'AppetitiveAM': APPETITIVE_TRIAL_TYPES,
               '1IFC': ONE_IFC_TRIAL_TYPES}
PASSIVE_TRIAL_TYPES = {'PassivePre': ['Passive-Pre'], 'PassivePost': ['Passive-Post'], 'Passive': ['Passive']}


def trial_types(recording):
    """Trial types to extract from a recording, or None if its session type is not analyzed."""
    if 'trial_types' in recording:  # set by legacy_recording, from the key file name
        return recording['trial_types']
    if recording['session_type'] in PASSIVE_TRIAL_TYPES:
        return PASSIVE_TRIAL_TYPES[recording['session_type']]
    if recording['session_type'] in ('Active', 'Extinction'):
        return TRIAL_TYPES.get(recording['paradigm'])
    return None


def has_aversive_trials(recording):
    """The recording is an aversive AM behavioral session (extinction included), with spout-driven outcomes."""
    return trial_types(recording) == AVERSIVE_TRIAL_TYPES


def read_metadata(path):
    """Read a metadata file; paths in ``files`` become usable as they are."""
    with open(path, encoding='utf-8') as f:
        recording = json.load(f)
    recording['files'] = {key: normpath(join(dirname(path), value)) for key, value in recording['files'].items()}
    recording['id'] = f'{recording["subject"]}_{recording["block"]}'
    recording['metadata_file'] = path
    return recording


def find_recordings(settings_dict):
    """Every recording of ``settings_dict['KEYS_PATH']`` and ``['SIGNALS_PATH']``.

    Recordings with a metadata file come first, ordered by the name of their
    dF/F file (as file listings order them, so in the same order as when the
    analysis listed the dF/F files); then the dF/F traces no metadata file
    lists, in listing order, with metadata from :func:`legacy_recording`.

    Returns
    -------
    list of dict
    """
    paths = glob(settings_dict['KEYS_PATH'] + sep + '*' + METADATA_SUFFIX)
    recordings = sorted((read_metadata(path) for path in paths),
                        key=lambda r: (basename(r['files'].get('dff', '')).upper(), r['id']))
    listed = {normcase(abspath(r['files']['dff'])) for r in recordings if 'dff' in r['files']}
    unlisted = [path for path in glob(settings_dict['SIGNALS_PATH'] + sep + '*dff.csv')
                if normcase(abspath(path)) not in listed]
    if unlisted:
        print(f'{len(unlisted)} dF/F trace(s) have no metadata file (MATLAB pipeline output?); '
              f'their key files are found by file name', flush=True)
        recordings += [legacy_recording(path, settings_dict) for path in unlisted]
    return recordings


def legacy_recording(path, settings_dict, is_dff=True):
    """Metadata of a recording that has no metadata file, from its file names.

    The rules are those the analysis used before metadata files: the subject
    is the file name up to the first ``_``, the date and time are the 6-digit
    numbers after it, and the key files are those of
    ``settings_dict['KEYS_PATH']`` whose names hold the subject, date and time.
    The paradigm comes from the path and ``settings_dict['EXPERIMENT_TYPE']``,
    the session type and trial types from the name of the ``_trialInfo.csv``.

    Parameters
    ----------
    path : str
        dF/F trace of the recording, or one of its key files (``is_dff=False``).
    settings_dict : dict
        Needs ``'KEYS_PATH'`` and ``'EXPERIMENT_TYPE'``.

    Returns
    -------
    dict
        A recording (see the module docstring), plus ``trial_types`` and
        ``time`` (HHMMSS). If it cannot be resolved, ``problem`` says why.
    """
    experiment = settings_dict['EXPERIMENT_TYPE'].lower()
    name = basename(path)[:-4]  # without '.csv'
    parts = re.split('_*_', name)
    subject, tag = parts[0], (parts[1] if len(parts) > 1 else '')
    recording = {'subject': subject, 'block': tag, 'id': name, 'paradigm': None, 'session_type': None,
                 'date': None, 'files': {'dff': path} if is_dff else {}, 'legacy': True}

    try:
        recording['date'] = find_date_in_tag(tag)
    except ValueError as error:
        recording['problem'] = str(error)
        return recording

    lowered = path.lower()
    if '1ifc' in lowered or '1ifc' in experiment:
        recording['paradigm'] = '1IFC'
    elif 'aversive' in lowered or 'passive' in lowered or 'aversiveam' in experiment:
        recording['paradigm'] = 'AversiveAM'
    elif 'appetitive' in lowered or 'appetitive' in experiment:
        recording['paradigm'] = 'AppetitiveAM'

    tag = tag.lower()
    if not ('1ifc' in tag or '1ifc' in experiment or 'aversive' in tag or 'appetitive' in tag or
            'appetitive' in experiment or 'passive' in tag or 'extinction' in tag):
        recording['problem'] = 'Experiment type not found in file name'
        return recording
    try:
        recording['time'] = find_timestamp_in_tag(tag)
    except ValueError as error:
        recording['problem'] = str(error)
        return recording

    pattern = settings_dict['KEYS_PATH'] + sep + subject + '*' + recording['date'] + '*' + recording['time'] + '*'
    found = glob(pattern + '_trialInfo.csv')
    if not found:
        recording['problem'] = 'Key not found for ' + name
        return recording
    recording['files']['trial_info'] = found[0]

    key = basename(found[0]).lower()
    if 'aversive' in key or 'extinction' in key:
        recording['session_type'] = 'Extinction' if 'extinction' in key else 'Active'
        recording['trial_types'] = AVERSIVE_TRIAL_TYPES
        extra = 'spout_timestamps', glob(pattern + 'spoutTimestamps.csv')
    elif 'passive' in key:
        recording['session_type'] = 'PassivePre' if 'pre' in key else 'PassivePost' if 'post' in key else 'Passive'
        recording['trial_types'] = PASSIVE_TRIAL_TYPES[recording['session_type']]
        extra = None, []
    elif 'appetitive' in key:
        recording['session_type'] = 'Active'
        recording['trial_types'] = APPETITIVE_TRIAL_TYPES
        extra = 'platform_timestamps', glob(pattern + 'platformTimestamps.csv')
    elif '1ifc' in key:
        recording['session_type'] = 'Active'
        recording['trial_types'] = ONE_IFC_TRIAL_TYPES
        extra = None, []
    else:
        recording['problem'] = 'Experiment type not found in key file name'
        return recording
    if extra[1]:
        recording['files'][extra[0]] = extra[1][0]
    return recording


def from_paths(paths, settings_dict):
    """Recordings from a list that may hold file paths (as notebooks passed before metadata files).

    A path listed in a metadata file gives that recording; any other path (a
    dF/F trace or a key file) gives :func:`legacy_recording` of it.
    Recordings (dicts) are kept.
    """
    if all(isinstance(path, dict) for path in paths):
        return list(paths)
    by_file = {}
    for recording in (read_metadata(p) for p in glob(settings_dict['KEYS_PATH'] + sep + '*' + METADATA_SUFFIX)):
        for file in recording['files'].values():
            by_file[normcase(abspath(file))] = recording
    return [path if isinstance(path, dict) else
            by_file.get(normcase(abspath(path))) or legacy_recording(path, settings_dict, path.endswith('dff.csv'))
            for path in paths]
