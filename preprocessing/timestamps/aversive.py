"""Aversive AM: timestamps and trial table of one recording."""
import warnings

import numpy as np
import pandas as pd

from preprocessing.tables import write_epoc_csv, write_table
from preprocessing.timestamps.drift import repair_drift


def trials_to_table(trials):
    """One row per trial; vector fields become ``name_1, name_2, ...`` columns."""
    columns = {}
    for name in trials[0]:
        values = [trial[name] for trial in trials]
        sizes = {np.size(v) for v in values}
        if sizes == {1}:
            columns[name] = [v if isinstance(v, str) else float(np.ravel(v)[0]) for v in values]
        elif len(sizes) == 1:
            stacked = np.array([np.ravel(v) for v in values])
            for i in range(stacked.shape[1]):
                columns[f'{name}_{i + 1}'] = stacked[:, i]
        else:  # empty in some trials
            columns[name] = [float(np.ravel(v)[0]) if np.size(v) == 1 else np.nan for v in values]
    return pd.DataFrame(columns)


def _trial_times(session, epocs, block):
    """Onset and offset of every trial from the ``TTyp`` epoc."""
    onsets = np.asarray(epocs['TTyp']['onset'], float)
    offsets = np.asarray(epocs['TTyp']['offset'], float)
    finished = np.isfinite(offsets)  # the recording can end before a trial does
    n = len(session.trials)
    if finished.sum() == n:
        return onsets[finished], offsets[finished]

    warnings.warn(f'{block}: {finished.sum()} trial TTLs but {n} ePsych trials')
    if onsets.size < n:
        return None
    return repair_drift([t['ComputerTimestamp'] for t in session.trials], onsets[:n], offsets[:n],
                        onsets[finished], offsets[finished], name=block)


def _find_session(sources, block):
    """The session recorded in ``block``; a later folder replaces an earlier one."""
    found = []
    for out_dir, sessions in sources:
        match = next((s for s in sessions if s.block == block), None)
        if match is not None and len(match.trials) > 1:
            found.append((out_dir, match))
    if len(found) > 1:
        warnings.warn(f'{block} matches several sessions ({", ".join(s.file.name for _, s in found)}); '
                      f'using {found[-1][1].file.name}')
    return found


def process_aversive(block_dir, info, sources):
    """Write the timestamp files and trial table of one recording.

    Sessions are matched by the block name ePsych recorded. Files go to
    ``<block_dir>/Info files/``; the trial table is also copied to the
    ``Behavior`` folder of the session's source.

    Parameters
    ----------
    block_dir : pathlib.Path
        Block folder made by the tank step.
    info : dict
        Its session metadata.
    sources : list of (pathlib.Path, list of Session)
        Output folder and sessions of each behavior folder.

    Returns
    -------
    (dict, dict) or None
        The files written (metadata ``files`` entries, relative to
        ``block_dir``) and the ``behavior`` metadata; None if the recording
        got none.
    """
    block = info['block']
    found = _find_session(sources, block)
    if not found:
        warnings.warn(f'{block}: no ePsych session (with trials) recorded this block name, so it gets no '
                      f'timestamps or trial table')
        return None
    out_dir, session = found[-1]
    subj, epocs = session.name, info['epocs']
    missing = [name for name in ('Spou', 'TTyp') if name not in epocs]
    if missing:
        warnings.warn(f'{block}: TTL lines {missing} were not recorded, so this recording gets no '
                      f'timestamps or trial table (dF/F is still computed). TTL lines found: {list(epocs) or "none"}')
        return None

    times = _trial_times(session, epocs, block)
    if times is None:
        warnings.warn(f'{block}: fewer trial TTLs than ePsych trials. Skipping this recording.')
        return None

    info_dir = block_dir / 'Info files'
    info_dir.mkdir(exist_ok=True)
    stem = f'{subj}_{block}'
    files = {}

    def output(key, suffix):
        files[key] = f'Info files/{stem}_{suffix}.csv'
        return block_dir / files[key]

    write_epoc_csv(output('spout_timestamps', 'spoutTimestamps'), subj, block, ['Spout_onset', 'Spout_offset'],
                   epocs['Spou']['onset'], epocs['Spou']['offset'])
    if 'LEDt' in epocs:
        write_epoc_csv(output('opto_timestamps', 'optoTimestamps'), subj, block, ['LED_onset', 'LED_offset'],
                       epocs['LEDt']['onset'], epocs['LEDt']['offset'])
    if 'Cam1' in epocs:
        write_epoc_csv(output('camera_timestamps', 'cameraTimestamps'), subj, block, ['Cam_frame_onset'],
                       epocs['Cam1']['onset'])

    onsets, offsets = times
    table = trials_to_table(session.trials).iloc[:onsets.size].copy()
    table['Trial_onset'], table['Trial_offset'] = onsets, offsets
    table['Subj_id'], table['behav_sessions_id'] = subj, block
    code = table.ResponseCode.astype(int)
    for label, key in (('Hit', 'hit'), ('Miss', 'miss'), ('CR', 'cr'), ('FA', 'fa')):
        table[label] = (code // (1 << (session.bits[key] - 1))) % 2

    write_table(output('trial_info', 'trialInfo'), table)
    write_table(out_dir / f'{stem}_trialInfo.csv', table)
    print(f'{block}: matched {session.file.name} ({len(table)} trials)')
    return files, {'epsych_file': str(session.file), 'subject': subj, 'trials': len(table),
                   'matched_by': 'block name recorded by ePsych'}
