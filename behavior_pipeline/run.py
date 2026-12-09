"""Behavior pipeline driver: one trial table per ePsych session, without photometry.

Writes the same per-session ``*_trialInfo.csv`` files as the behavior step of
the photometry pipeline (``Data/Behavioral performance``), but for every
session in the subjects' ePsych folders, recorded or not. Trial onsets and
offsets come from the recording's TTLs, so these tables do not have them.

Output: ``OUTPUT_DIR/<source folder>/<subj>_<dd-Mon-yyyy>_trialInfo.csv``, where
the source folder is the subject's ePsych subfolder (for example
``4A_adaptiveDelay``), or the subject folder itself if it has none.
"""
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from preprocessing import epsych_io
from preprocessing.tables import write_table
from preprocessing.timestamps import EXPERIMENT_TYPES, find_source_folders
from preprocessing.timestamps.aversive import trials_to_table

DEFAULT_SETTINGS = {
    'EXPERIMENT_TYPE': None,  # 'aversiveAM' or 'appetitiveAM'
    'BEHAVIOR_DIR': None,  # ePsych files, one subfolder per subject (SUBJ-ID-####); None: a dialog asks
    'OUTPUT_DIR': None,  # folder for the trial tables; None: a dialog asks
    'SUBJECTS': None,  # subject folder names; None = all; []: chosen from a list of the subjects in BEHAVIOR_DIR
}


def _seconds_from_first_trial(trials):
    """``ComputerTimestamp`` of each trial (a date vector), in seconds from the first trial's."""
    times = [epsych_io.datevec_to_datetime(trial['ComputerTimestamp']) for trial in trials]
    return [round((time - times[0]).total_seconds(), 6) for time in times]


def _session_date(session):
    """The session date (``dd-Mon-yyyy``) from the ePsych metadata, not the file name (renamed by hand at times)."""
    if session.date:
        return session.date
    when = datetime.fromtimestamp(session.file.stat().st_mtime)
    warnings.warn(f'{session.file.name} records no date or start time; using its file date, {when:%d-%b-%Y}')
    return epsych_io.format_date(when)


def write_aversive_behavior(sessions, out_dir):
    """Write ``<subj>_<dd-Mon-yyyy>_trialInfo.csv`` for every day with an aversive session.

    Subject and date are read from the ePsych metadata, not from the file
    name. Sessions of one subject on the same day are joined into one file,
    in order, with ``TrialID`` continuing across them; a warning says so
    when they recorded blocks of different kinds (for example an active and
    a passive session in the same folder). Columns are the ePsych fields plus
    ``Subj_id``, ``behav_sessions_id`` (the date), ``Hit, Miss, CR, FA``
    (from ``ResponseCode`` and each session's bits) and ``TimestampSeconds``
    (trial start, s from the day's first trial, from the ePsych computer
    clock), in the order of the MATLAB behavior pipeline.

    Parameters
    ----------
    sessions : list of Session
        Sessions of one behavior folder, oldest first.
    out_dir : str or pathlib.Path
        Folder to write to.

    Returns
    -------
    int
        Number of files written.
    """
    by_file = {}  # file name: sessions, in order
    for session in sessions:
        if len(session.trials) <= 1:  # as in the photometry pipeline: one trial = not a session
            print(f'Skipping {session.file.name}: no trials')
            continue
        if 'ResponseCode' not in session.trials[0]:
            warnings.warn(f'{session.file.name} has no ResponseCode; skipped')
            continue
        by_file.setdefault(f'{session.name}_{_session_date(session)}_trialInfo.csv', []).append(session)

    for filename, day in by_file.items():
        tables = []
        for session in day:
            table = trials_to_table(session.trials)
            code = table.ResponseCode.astype(int)
            for label, key in (('Hit', 'hit'), ('Miss', 'miss'), ('CR', 'cr'), ('FA', 'fa')):
                table[label] = (code // (1 << (session.bits[key] - 1))) % 2
            if tables and 'TrialID' in table and 'TrialID' in tables[-1]:
                table['TrialID'] += tables[-1]['TrialID'].max()
            tables.append(table)
        if len(day) > 1:
            print(f'{filename}: joined {len(day)} sessions of the same day ({", ".join(s.file.name for s in day)})')
            kinds = {s.block.rsplit('-', 2)[0] for s in day if s.block}
            if len(kinds) > 1:
                warnings.warn(f'{filename} joins sessions that recorded different kinds of blocks '
                              f'({", ".join(sorted(kinds))}); keep them in separate folders to keep them apart')
        table = pd.concat(tables, ignore_index=True)
        table['Subj_id'], table['behav_sessions_id'] = day[0].name, _session_date(day[0])
        table['TimestampSeconds'] = _seconds_from_first_trial([trial for s in day for trial in s.trials])
        ending = ['Subj_id', 'behav_sessions_id', 'Hit', 'Miss', 'CR', 'FA', 'TimestampSeconds']
        write_table(Path(out_dir) / filename, table[[c for c in table if c not in ending] + ending])
    return len(by_file)


def _ask_missing(s, settings):
    """Ask in dialogs for the folders and subjects left empty; the answers also go into ``settings``."""
    if s['BEHAVIOR_DIR'] and s['OUTPUT_DIR'] and s['SUBJECTS'] != []:
        return
    from preprocessing import dialogs  # tkinter, only when a dialog is needed
    asked = {}

    def answer(key, value):
        if not value:
            raise ValueError(f'Setting {key} is required (nothing was chosen in the dialog)')
        s[key] = asked[key] = value

    if not s['BEHAVIOR_DIR']:
        answer('BEHAVIOR_DIR', dialogs.choose_folder('ePsych files, one subfolder per subject (BEHAVIOR_DIR)'))
    if not s['OUTPUT_DIR']:
        answer('OUTPUT_DIR', dialogs.choose_folder('Folder for the trial tables (OUTPUT_DIR)'))
    if s['SUBJECTS'] == []:
        if not Path(s['BEHAVIOR_DIR']).is_dir():
            raise FileNotFoundError(f'Not found:\n  BEHAVIOR_DIR {s["BEHAVIOR_DIR"]}')
        answer('SUBJECTS', dialogs.choose_subjects(s['BEHAVIOR_DIR']))
    settings.update(asked)
    print('Chosen in dialogs (put these in the settings to skip the dialogs next time):')
    for key, value in asked.items():
        print(f"    '{key}': " + (f"r'{value}'," if isinstance(value, str) else f'{value!r},'))


def run_behavior(settings):
    """Write a trial table for every ePsych session of the chosen subjects.

    Parameters
    ----------
    settings : dict
        See :data:`DEFAULT_SETTINGS`; keys left out take the default.
        ``BEHAVIOR_DIR`` and ``OUTPUT_DIR`` left empty, and ``SUBJECTS``
        set to ``[]``, are asked for in dialogs, and the answers are written
        into ``settings``.

    Returns
    -------
    dict
        Number of trial tables written for each subject.
    """
    unknown = set(settings) - set(DEFAULT_SETTINGS)
    if unknown:
        raise KeyError(f'Unknown settings: {sorted(unknown)}')
    s = {**DEFAULT_SETTINGS, **settings}
    if s['EXPERIMENT_TYPE'] not in EXPERIMENT_TYPES:
        raise ValueError(f'EXPERIMENT_TYPE must be one of {EXPERIMENT_TYPES}, not {s["EXPERIMENT_TYPE"]!r}')
    if isinstance(s['SUBJECTS'], str):
        raise TypeError("SUBJECTS must be a list, e.g. ['SUBJ-ID-1234']")
    _ask_missing(s, settings)

    behavior_dir, output_dir = Path(s['BEHAVIOR_DIR']), Path(s['OUTPUT_DIR'])
    if not behavior_dir.is_dir():
        raise FileNotFoundError(f'Not found:\n  BEHAVIOR_DIR {behavior_dir}')
    subjects = s['SUBJECTS'] or sorted(p.name for p in behavior_dir.iterdir()
                                       if p.is_dir() and not p.name.startswith('.'))
    missing = [name for name in subjects if not (behavior_dir / name).is_dir()]
    if missing:
        raise FileNotFoundError('Not found:\n  ' + '\n  '.join(str(behavior_dir / name) for name in missing))

    counts = {}
    for subject in subjects:
        print(f'\n===== {subject} =====')
        sources = find_source_folders(behavior_dir / subject)
        if not sources:
            warnings.warn(f'{subject}: no ePsych files found')
        counts[subject] = 0
        for folder in sources:
            print(f'Loading ePsych sessions in {folder}...')
            sessions = epsych_io.load_source_folder(folder)
            if not sessions:
                continue
            out_dir = output_dir / folder.name
            out_dir.mkdir(parents=True, exist_ok=True)
            if s['EXPERIMENT_TYPE'] == 'appetitiveAM':
                for session in sessions:
                    epsych_io.add_outcomes(session)
                n = epsych_io.write_appetitive_behavior(sessions, out_dir)
            else:
                n = write_aversive_behavior(sessions, out_dir)
            counts[subject] += n
            print(f'{n} trial table(s) written to {out_dir}')
    print(f'\nDone: {sum(counts.values())} trial tables in {output_dir}')
    return counts
