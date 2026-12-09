"""Load ePsych behavior files and write the appetitive per-session trial files.

Replaces ``caraslab_combinefiles.m``, ``caraslab_appetitive_select_columns.m``
and ``decode_appetitive_respcode.m``. The combined ``*_allSessions.mat`` file
is not recreated: the sessions are kept in memory instead.
"""
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from matio import load_from_mat

from preprocessing.tables import write_table

MONTHS = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
APPETITIVE_BITS = ('Hit', 'Miss', 'CR', 'FA', 'Abort')  # RespCode bits 1 to 5
DEFAULT_BITS = {'hit': 1, 'miss': 2, 'cr': 3, 'fa': 4}


@dataclass
class Session:
    """One ePsych session.

    Attributes
    ----------
    file : pathlib.Path
        Source file.
    name : str
        Subject ID.
    date : str
        Session date, ``dd-Mon-yyyy``.
    start : datetime.datetime or None
        Session start, when the file records it.
    block : str or None
        Synapse block recorded with the session (aversive files).
    bits : dict
        Bit numbers of ``hit``, ``miss``, ``cr`` and ``fa`` in ``ResponseCode``.
    trials : list of dict
        One dict per trial, field name to value, in the file's field order.
    """
    file: Path
    name: str
    date: str
    start: datetime
    block: str
    bits: dict
    trials: list


def _value(x):
    """Unwrap a value returned by ``mat-io`` into a scalar, string or array."""
    if isinstance(x, np.ndarray):
        if x.dtype.kind == 'U':
            return str(x.flat[0]) if x.size == 1 else ('' if x.size == 0 else x)
        if x.size == 1 and x.dtype.kind in 'biuf':
            return float(x.flat[0])
        if x.size == 1 and x.dtype.kind == 'M':
            return x.flat[0]
    return x


def _fields(struct):
    """Return the fields of a 1x1 MATLAB struct as a dict."""
    if struct is None or not getattr(struct, 'dtype', None) or not struct.dtype.names or struct.size == 0:
        return {}
    return {name: struct[name].flat[0] for name in struct.dtype.names}


def _text(x):
    x = _value(x) if x is not None else None
    return x if isinstance(x, str) and x else None


def datevec_to_datetime(vector):
    """Convert a MATLAB date vector ``[year month day hour minute seconds]``."""
    year, month, day, hour, minute, second = np.ravel(vector).astype(float)
    return (datetime(int(year), int(month), int(day), int(hour), int(minute))
            + timedelta(microseconds=round(second * 1e6)))


def _datetime(x):
    """Convert a MATLAB datetime or date vector; return None if it is neither."""
    if x is None:
        return None
    x = np.asarray(x)
    if x.dtype.kind == 'M':
        return x.flat[0].astype('datetime64[us]').item()
    if x.dtype.kind == 'f' and x.size == 6:
        return datevec_to_datetime(x)
    return None


def format_date(when):
    """``dd-Mon-yyyy`` with English month names, whatever the computer's language."""
    return f'{when.day:02d}-{MONTHS[when.month - 1]}-{when.year}'


def load_session(path, default_name):
    """Load one ePsych ``.mat`` file.

    Handles the normal files (``Data``, ``Info``) of both protocols and the
    recovered crash files (``data``, ``info``).

    Parameters
    ----------
    path : str or pathlib.Path
        ePsych file.
    default_name : str
        Subject ID to use if the file does not record one (appetitive files).

    Returns
    -------
    Session
    """
    path = Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # mat-io warns about classes it keeps opaque
        content = load_from_mat(str(path))

    recovered = 'Data' not in content
    data = content['data' if recovered else 'Data']
    info = _fields(content.get('info' if recovered else 'Info'))
    subject = _fields(info.get('Subject'))

    names = data.dtype.names
    columns = {name: data[name].ravel() for name in names}
    trials = [{name: _value(columns[name][i]) for name in names} for i in range(data.size)]

    start = _datetime(info.get('StartTime'))
    name = _text(subject.get('Name') if recovered else info.get('Name')) or default_name
    date = _text(info.get('StartDate') if recovered else info.get('Date'))
    if date is None and start is not None:
        date = format_date(start)

    ephys = _fields(info.get('ephys')) or _fields(subject.get('ephys'))
    bits = {key: int(_value(value)) for key, value in _fields(info.get('Bits')).items()}

    return Session(file=path, name=name, date=date, start=start, block=_text(ephys.get('block')),
                   bits=bits or dict(DEFAULT_BITS), trials=trials)


def session_files(folder):
    """The ePsych files of a folder (stray ``test.mat`` and combined files left out)."""
    return sorted(p for p in Path(folder).glob('*.mat')
                  if not p.name.startswith('.') and p.name.lower() != 'test.mat'
                  and not p.name.endswith('allSessions.mat'))


def load_source_folder(folder):
    """Load every session of one behavior folder, oldest first.

    Files that cannot be read are skipped with a warning.
    """
    files = session_files(folder)
    if not files:
        return []
    subj_id = files[0].name.split('_')[0]

    sessions = []
    for path in files:
        try:
            sessions.append(load_session(path, subj_id))
        except Exception as error:
            warnings.warn(f'Could not load {path}: {type(error).__name__}: {error}')

    def when(session):
        if session.start is not None:
            return session.start
        try:
            day, month, year = session.date.split('-')
            return datetime(int(year), MONTHS.index(month) + 1, int(day))
        except (AttributeError, ValueError):
            return datetime.fromtimestamp(session.file.stat().st_mtime)

    return sorted(sessions, key=lambda s: (when(s), s.file.name))


def decode_respcode(resp_code):
    """Unmask an appetitive ``RespCode``.

    Bit 1 hit, 2 miss, 3 correct reject (catch trial, held through the window),
    4 false alarm (catch trial, left early), 5 abort (left the platform early).

    Returns
    -------
    dict
        ``Hit, Miss, CR, FA, Abort``, each 0.0 or 1.0.
    """
    code = int(resp_code)
    return {label: float((code >> bit) & 1) for bit, label in enumerate(APPETITIVE_BITS)}


def add_outcomes(session):
    """Add ``Hit, Miss, CR, FA, Abort, Outcome`` to every appetitive trial."""
    for trial in session.trials:
        if 'RespCode' not in trial:
            return
        bits = decode_respcode(trial['RespCode'])
        trial.update(bits)
        # RespCode 0 (no outcome bit) = trial never finished
        trial['Outcome'] = next((label for label in APPETITIVE_BITS if bits[label]), 'Unknown')


def scalar_columns(trials):
    """Names of the fields that hold one number or one text in every trial."""
    if not trials:
        return []
    columns = []
    for name in trials[0]:
        values = [trial.get(name) for trial in trials]
        if all(isinstance(v, (float, int, bool)) for v in values) or all(isinstance(v, str) for v in values):
            columns.append(name)
    return columns


def trial_table(trials, columns):
    """Make a DataFrame of the chosen scalar columns."""
    return pd.DataFrame({name: [trial[name] for trial in trials] for name in columns})


def write_appetitive_behavior(sessions, out_dir):
    """Write ``<subj>_<dd-Mon-yyyy>_trialInfo.csv`` for every session with finished trials.

    This does not need a recording. Sessions of one folder share a column
    order. Sessions of one subject on the same day are joined into one file,
    in order, with ``TrialIndex`` continuing across them (a later session's
    first trial follows the earlier session's last).

    Parameters
    ----------
    sessions : list of Session
        Sessions of one behavior folder, oldest first, after :func:`add_outcomes`.
    out_dir : str or pathlib.Path
        Folder to write to.

    Returns
    -------
    int
        Number of files written.
    """
    columns = []
    for session in sessions:
        columns += [c for c in scalar_columns(session.trials) if c not in columns]

    by_file = {}  # file name: (tables, session files), in session order
    for session in sessions:
        trials = session.trials
        if not trials or all(trial.get('Outcome') == 'Unknown' for trial in trials):
            print(f'Skipping a {session.name} session on {session.date}: no finished trials')
            continue
        valid = set(scalar_columns(trials))
        table = trial_table(trials, [c for c in columns if c in valid])
        table['Subj_id'] = session.name
        table['behav_sessions_id'] = session.date
        tables, files = by_file.setdefault(f'{session.name}_{session.date}_trialInfo.csv', ([], []))
        tables.append(table)
        files.append(session.file.name)

    for filename, (tables, files) in by_file.items():
        if len(tables) > 1:
            print(f'{filename}: joined {len(tables)} sessions of the same day ({", ".join(files)})')
            for earlier, table in zip(tables, tables[1:]):
                if 'TrialIndex' in table and 'TrialIndex' in earlier:
                    table['TrialIndex'] += earlier['TrialIndex'].max()
        table = pd.concat(tables, ignore_index=True)
        order = [c for c in columns if c in table] + ['Subj_id', 'behav_sessions_id']
        write_table(Path(out_dir) / filename, table[order])
    return len(by_file)
