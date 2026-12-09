"""Compare the Python preprocessing with the output of the MATLAB pipeline.

For every recording MATLAB processed, the recording is read again from the
tank and run through the Python steps in a temporary folder; then:

* tank step: raw signals (``_rawRecording.csv``) and events (``.info``);
* behavior step: event and trial files (``Info files``) and the files in
  the tank's ``Behavior`` folder;
* dF/F (``_dff.csv``), computed with the ``'caraslab'`` preset (not the
  default), MATLAB's ``p=0.5`` and MATLAB's saved
  time ranges, twice: from MATLAB's own raw file (the calculation alone) and
  from the tank (the whole chain; MATLAB's raw file rounded the signals to 7
  digits).

dF/F agrees to about 1e-7 SD on most recordings but only to about 1e-4 SD on
some: the airPLS baseline solves a very stiff linear system, which MATLAB and
SciPy round differently (two SciPy solvers already differ by about 1e-6 mV),
and a sample that lands on the other side of the baseline gets a different
weight in the next iteration. Hence ``DFF_TOLERANCE``.

Nothing in the MATLAB folders changes. The temporary folder of each tank is
deleted once the tank is checked.

Usage (from the repository root)::

    .venv\\Scripts\\python -m tests.check_against_matlab --experiment aversiveAM ^
        --project "<MATLAB project folder>" --tanks "<tank root>" --workers 4

``--tank`` (one or more tank folders) and ``--blocks`` limit the check; by
default every tank of the project found in the tank root is checked, with every
block MATLAB processed. ``--report`` saves the results as CSV.

Accepted differences: MATLAB wrote ``Time`` with 7 significant digits
(compared with a relative tolerance of 1e-6; one sample at a time-range edge
may differ, see :func:`compare_dff_from_tank`), and its aversive camera files
have a header bug that puts the first frame on the header line (read as such
here). Files and columns only the Python version writes are listed, not
failed. A behavior file MATLAB left in a folder the session is no longer in
shows as not written.
"""
import argparse
import contextlib
import io
import shutil
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from preprocessing import dff, tank_io, timestamps

DFF_TOLERANCE = 1e-3  # largest accepted difference in dF/F traces (SD units); see above
TABLE_TOLERANCE = 1e-6  # in event and trial files
RELATIVE_TOLERANCE = 1e-6  # raw signals and Time, which MATLAB wrote in single precision


def _close(a, b, tolerance, relative=False):
    """Largest difference and whether every value agrees (NaN = NaN, Inf = Inf)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    with np.errstate(invalid='ignore'):
        gap = np.where(same, 0.0, np.abs(a - b))
    limit = tolerance * np.abs(b) + 1e-9 if relative else tolerance
    return float(np.nanmax(gap, initial=0)), bool(np.all(same | (gap <= limit)))


def compare_table(new, reference, tolerance=TABLE_TOLERANCE, relative_columns=('Time',)):
    """Compare a CSV (or DataFrame) with MATLAB's.

    Returns
    -------
    problems : list of str
        Empty if the files agree.
    notes : list of str
        Columns only in the new file.
    largest : float
        Largest absolute difference in the numeric columns.
    """
    if not isinstance(new, pd.DataFrame) and not Path(new).is_file():
        return ['not written'], [], np.nan
    a = new if isinstance(new, pd.DataFrame) else pd.read_csv(new)
    b = reference if isinstance(reference, pd.DataFrame) else pd.read_csv(reference)
    if len(a) != len(b):
        return [f'{len(a)} rows, MATLAB {len(b)}'], [], np.nan
    problems = [f'column {c} missing' for c in b.columns if c not in a.columns]
    notes = [f'extra column {c}' for c in a.columns if c not in b.columns]
    largest = 0.0
    for c in b.columns.intersection(a.columns):
        if pd.api.types.is_numeric_dtype(b[c]) and pd.api.types.is_numeric_dtype(a[c]):
            gap, ok = _close(a[c], b[c], RELATIVE_TOLERANCE if c in relative_columns else tolerance,
                             relative=c in relative_columns)
            if c not in relative_columns:
                largest = max(largest, gap)
            if not ok:
                problems.append(f'{c} differs by up to {gap:.2g}')
        elif not a[c].astype(str).equals(b[c].astype(str)):
            problems.append(f'{c} differs')
    return problems, notes, largest


def _pair_range(ours, theirs, fs):
    """Pair the rows of one time range, allowing one sample more or less at each edge.

    Both are the contiguous samples of the range; ``theirs`` has MATLAB's
    rounded times. Tries starting one sample apart either way and keeps the
    shift whose times agree best. Returns (row numbers in ours, in theirs) or
    None if the rows cannot be paired that way.
    """
    best = None
    for shift in (-1, 0, 1):
        a, b = ours[max(shift, 0):], theirs[max(-shift, 0):]
        n = min(len(a), len(b))
        if n:
            error = np.median(np.abs(a.Time.to_numpy()[:n] - b.Time.to_numpy()[:n]))
            if best is None or error < best[0]:
                best = error, a.index[:n], b.index[:n], len(a) - len(b)
    if best is None or best[0] > 0.25 / fs or abs(best[3]) > 1:
        return None
    return best[1], best[2]


def compare_dff_from_tank(new, reference, tranges, fs):
    """Compare dF/F computed from the tank with MATLAB's.

    MATLAB wrote ``Time`` with 7 significant digits and its saved time ranges
    come from those rounded times, so the sample at a range edge can fall on
    the other side of it. When the row counts differ, the rows are paired
    range by range; one unpaired sample per range edge is noted, not failed,
    and the paired rows are compared as usual.
    """
    if not Path(new).is_file():
        return ['not written'], [], np.nan
    a, b = pd.read_csv(new), pd.read_csv(reference)
    if len(a) == len(b):
        return compare_table(a, b, DFF_TOLERANCE)
    mismatch = [f'{len(a)} rows, MATLAB {len(b)}'], [], np.nan
    ours, theirs, counted = [], [], [0, 0]
    for lo, hi in tranges:
        rows = [t[(t.Time >= lo - 2 / fs) & (t.Time <= hi + 2 / fs)] for t in (a, b)]
        pairs = _pair_range(*rows, fs)
        if pairs is None:
            return mismatch
        ours.append(pairs[0])
        theirs.append(pairs[1])
        counted = [counted[0] + len(rows[0]), counted[1] + len(rows[1])]
    if counted != [len(a), len(b)]:  # rows outside the ranges, or in two of them
        return mismatch
    ours, theirs = np.concatenate(ours), np.concatenate(theirs)
    problems, notes, largest = compare_table(a.loc[ours].reset_index(drop=True),
                                             b.loc[theirs].reset_index(drop=True), DFF_TOLERANCE)
    unpaired = len(a) + len(b) - 2 * len(ours)
    return problems, notes + [f'{unpaired} sample(s) at a range edge only on one side (MATLAB Time had 7 digits)'], \
        largest


def compare_camera(new, reference):
    """Compare camera frame files; MATLAB's header line also holds the first frame."""
    if not Path(new).is_file():
        return ['not written']
    lines = Path(reference).read_text().splitlines()
    frames = [lines[0].split(',')[-1]] + [line.split(',')[2] for line in lines[1:]]
    ours = pd.read_csv(new, dtype=str).Cam_frame_onset.tolist()
    if len(ours) != len(frames):
        return [f'{len(ours)} frames, MATLAB {len(frames)}']
    return [] if ours == frames else ['frame times differ']


def _matlab_array(node):
    if node.attrs.get('MATLAB_empty'):
        return np.array([])
    return np.asarray(node[()], float).ravel()


def compare_epocs(info, matlab_info):
    """Compare the events of a block with those in MATLAB's ``.info`` file."""
    problems = []
    with h5py.File(matlab_info, 'r') as f:
        reference = f['epData']['epocs']
        names = set(reference)
        if set(info['epocs']) != names:
            problems.append(f'epocs only in MATLAB: {sorted(names - set(info["epocs"]))}, '
                            f'only here: {sorted(set(info["epocs"]) - names)}')
        for name in sorted(names & set(info['epocs'])):
            for key in ('onset', 'offset', 'data'):
                ours, theirs = np.asarray(info['epocs'][name][key], float), _matlab_array(reference[name][key])
                if ours.size != theirs.size:
                    problems.append(f'{name}.{key}: {ours.size} events, MATLAB {theirs.size}')
                    continue
                gap, ok = _close(ours, theirs, TABLE_TOLERANCE)
                if not ok:
                    problems.append(f'{name}.{key} differs by up to {gap:.2g}')
    return problems


def compare_raw(new, reference):
    a, b = pd.read_csv(new), pd.read_csv(reference)
    if len(a) != len(b):
        return [f'{len(a)} samples, MATLAB {len(b)}']
    problems = []
    for c in b.columns:
        gap, ok = _close(a[c], b[c], RELATIVE_TOLERANCE, relative=True)
        if not ok:
            problems.append(f'{c} differs by up to {gap:.2g}')
    return problems


def matlab_blocks(reference_tank):
    """Blocks of a MATLAB tank folder that went through the tank step."""
    return [name for name in tank_io.list_blocks(reference_tank)
            if (reference_tank / name / f'{name}_rawRecording.csv').is_file()]


def check_tank(experiment, project, tanks, tank_id, blocks=None):
    """Check one tank. Returns (result rows, log text)."""
    project, reference_tank = Path(project), Path(project) / tank_id
    if blocks:  # those of this tank
        blocks = [block for block in blocks if (Path(tanks) / tank_id / block).is_dir()]
        if not blocks:
            return [], ''
    else:
        blocks = matlab_blocks(reference_tank)
    rows, log = [], io.StringIO()

    def add(block, item, problems, notes=(), largest=np.nan, seconds=np.nan):
        rows.append(dict(tank=tank_id, block=block, item=item, ok=not problems,
                         problems='; '.join(problems), notes='; '.join(notes), largest=largest, seconds=seconds))

    with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(log), \
            warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        save_dir = Path(temporary) / tank_id
        done = tank_io.reformat_tank(Path(tanks) / tank_id, save_dir, blocks)
        for block in set(blocks) - set(done):
            add(block, 'tank', ['could not be read'])

        sources = timestamps.find_source_folders(project / 'matlab_data_files' / dff.subject_from_tank(tank_id))
        timestamps.process_behavior(experiment, sources, save_dir)

        for block in done:
            ours, reference = save_dir / block, reference_tank / block
            add(block, 'raw recording', compare_raw(ours / f'{block}_rawRecording.csv',
                                                     reference / f'{block}_rawRecording.csv'))
            if (reference / f'{block}.info').is_file():
                add(block, 'events (.info)', compare_epocs(tank_io.load_info(ours), reference / f'{block}.info'))

            for path in sorted((reference / 'Info files').glob('*.csv')):
                new = ours / 'Info files' / path.name
                if path.name.endswith('_cameraTimestamps.csv') and experiment == 'aversiveAM':
                    add(block, path.name, compare_camera(new, path))
                else:
                    add(block, path.name, *compare_table(new, path))
            known = {p.name for p in (reference / 'Info files').glob('*.csv')}
            for path in sorted((ours / 'Info files').glob('*.csv')):
                if path.name not in known:
                    add(block, path.name, [], ['only written here'])

            matlab_dff = list(reference.glob('*_dff.csv'))
            tranges = dff.read_tranges(reference)
            if matlab_dff and tranges:
                raw = pd.read_csv(reference / f'{block}_rawRecording.csv')
                table, _ = dff.compute_dff(raw.Time, raw.Ch465_mV, raw.Ch405_mV, tranges, airpls_settings={'p': 0.5},
                                           dff_settings='caraslab')
                add(block, 'dF/F from MATLAB raw file', *compare_table(table, matlab_dff[0], DFF_TOLERANCE))

                start = time.perf_counter()
                dff.process_block(ours, tranges=tranges, airpls_settings={'p': 0.5}, make_plot=False,
                                  dff_settings='caraslab')
                seconds = time.perf_counter() - start
                problems, notes, largest = compare_dff_from_tank(ours / matlab_dff[0].name, matlab_dff[0], tranges,
                                                                 tank_io.load_info(ours)['fs'])
                add(block, 'dF/F from tank', problems, notes, largest, seconds)

        # behavior files named after a recording are only checked if that recording was
        all_blocks = tank_io.list_blocks(reference_tank)
        for folder in sorted((reference_tank / 'Behavior').glob('*')):
            for path in sorted(folder.glob('*_trialInfo.csv')):
                recording = next((b for b in all_blocks if b in path.name), None)
                if recording is not None and recording not in done:
                    continue
                add('Behavior', f'{folder.name}/{path.name}',
                    *compare_table(save_dir / 'Behavior' / folder.name / path.name, path))
        for path in sorted((save_dir / 'Behavior').glob('*/*_trialInfo.csv')):
            if not (reference_tank / 'Behavior' / path.parent.name / path.name).is_file():
                add('Behavior', f'{path.parent.name}/{path.name}', [], ['only written here'])

    for warning in caught:
        if not issubclass(warning.category, ResourceWarning):  # tdt leaves the .tnt file open
            print(f'WARNING: {warning.message}', file=log)
    return rows, log.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--experiment', required=True, choices=timestamps.EXPERIMENT_TYPES)
    parser.add_argument('--project', required=True, help='MATLAB project folder')
    parser.add_argument('--tanks', required=True, help='folder holding the tank folders')
    parser.add_argument('--tank', nargs='+', help='tank folders to check (default: all)')
    parser.add_argument('--blocks', nargs='+', help='blocks to check (default: all MATLAB processed)')
    parser.add_argument('--workers', type=int, default=1, help='tanks checked at the same time')
    parser.add_argument('--report', help='save the results to this CSV file')
    parser.add_argument('--log', help='save what the pipeline printed, and its warnings, to this file')
    args = parser.parse_args()

    tank_ids = args.tank or [name for name in tank_io.list_blocks(args.project)
                             if name.startswith('SUBJ-') and (Path(args.tanks) / name).is_dir()]
    if args.blocks:
        missing = [b for b in args.blocks if not any((Path(args.tanks) / t / b).is_dir() for t in tank_ids)]
        if missing:
            print(f'Blocks not in these tanks, not checked: {missing}')
    rows, logs = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(check_tank, args.experiment, args.project, args.tanks, tank_id, args.blocks): tank_id
                for tank_id in tank_ids}
        for job in as_completed(jobs):
            tank_rows, log = job.result()
            rows += tank_rows
            logs.append(f'===== {jobs[job]} =====\n{log}')
            failed = [r for r in tank_rows if not r['ok']]
            print(f'{jobs[job]}: {len(tank_rows)} checks, {len(failed)} differ')
            for r in failed:
                print(f'  DIFF {r["block"]} {r["item"]}: {r["problems"]}')

    table = pd.DataFrame(rows)
    if args.report:
        table.to_csv(args.report, index=False)
    if args.log:
        Path(args.log).write_text('\n'.join(logs), encoding='utf-8')
    n_blocks = len(table.loc[table.block != 'Behavior', ['tank', 'block']].drop_duplicates())
    print(f'\n{len(table)} checks on {n_blocks} recordings of {len(tank_ids)} tanks: {(~table.ok).sum()} differ')
    for item in ('dF/F from MATLAB raw file', 'dF/F from tank'):
        traces = table[table.item == item]
        if len(traces):
            print(f'{item}: {len(traces)} recordings, largest difference {traces.largest.max():.2g} SD')
    if table.seconds.notna().any():
        print(f'dF/F took {table.seconds.median():.0f} s per recording (median)')
    return int((~table.ok).any())


if __name__ == '__main__':
    raise SystemExit(main())
