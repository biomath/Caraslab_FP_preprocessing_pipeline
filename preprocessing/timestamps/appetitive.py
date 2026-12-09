"""Appetitive AM: timestamps and trial table of one recording.

Translates the ``appetitiveAM_synapse`` case of
``caraslab_outputBehaviorTimestamps.m`` and ``estimate_appetitive_trial_ends.m``.
All times are on the recording clock, in seconds.
"""
import re
import warnings
from datetime import datetime

import numpy as np

from preprocessing.epsych_io import decode_respcode, scalar_columns, trial_table
from preprocessing.tables import write_epoc_csv, write_table

MAX_START_DIFFERENCE = 30 * 60  # s, between ePsych start and block start
TROUGH_MAX_GAP = 0.5  # s; shorter breaks of the trough beam are one visit
MAX_SOUND_ERROR = 0.25  # s, between the sound TTL and the predicted onset
LATE_PULSE_TOLERANCE = 0.01  # s


def estimate_trial_ends(trials, plat_offsets):
    """Rebuild trial end times for blocks recorded without ``RCod``.

    ePsych logs ``computerTimestamp`` at trial end. It is mapped onto the
    recording clock with a linear fit to abort trials, which end exactly when
    the animal leaves the platform.

    Parameters
    ----------
    trials : list of dict
        Trials with ``computerTimestamp`` and ``RespCode``.
    plat_offsets : array_like
        Platform epoc offsets.

    Returns
    -------
    numpy.ndarray or None
        None if there is no timestamp or too few aborts can be matched (5 needed).
    """
    coarse_tol, fine_tol, min_matched = 0.5, 0.25, 5
    if not trials or 'computerTimestamp' not in trials[0]:
        return None
    stamps = np.array([t['computerTimestamp'] for t in trials], dtype='datetime64[ns]')
    t = (stamps - stamps[0]) / np.timedelta64(1, 's')
    plat = np.asarray(plat_offsets, float)
    plat = plat[np.isfinite(plat)]

    abort = np.flatnonzero([decode_respcode(trial['RespCode'])['Abort'] for trial in trials])
    if abort.size < min_matched or not plat.size:
        return None
    ta = t[abort]

    # Coarse clock offset: the abort/platform-offset pairing that lines up the most aborts
    candidates = (plat[:, None] - ta[None, :]).ravel(order='F')
    matches = np.array([(np.abs(plat[:, None] - (ta + c)[None, :]).min(axis=0) < coarse_tol).sum()
                        for c in candidates])
    best = int(np.argmax(matches))
    if matches[best] < min_matched:
        return None
    line, tol = np.array([1.0, candidates[best]]), coarse_tol

    def match():
        distance = np.abs(plat[:, None] - np.polyval(line, ta)[None, :])
        return distance.min(axis=0), distance.argmin(axis=0)

    for _ in range(3):  # linear fit (offset + drift), re-matching with the tighter tolerance
        distance, j = match()
        ok = distance < tol
        if ok.sum() < min_matched:
            return None
        line, tol = np.polyfit(ta[ok], plat[j[ok]], 1), fine_tol
    distance, j = match()
    ok = distance < fine_tol
    residual = plat[j[ok]] - np.polyval(line, ta[ok])

    ends = np.polyval(line, t)
    ends[abort[ok]] = plat[j[ok]]
    print(f'Trial ends rebuilt from computerTimestamp: {ok.sum()} of {abort.size} aborts matched '
          f'(residual SD {1000 * residual.std(ddof=1):.0f} ms, max {1000 * np.abs(residual).max():.0f} ms)')
    return ends


def _find_session(sources, block):
    """The session that started closest to the block (by its name), within 30 minutes.

    Returns (session, its start minus the block's in s), or (None, None).
    """
    token = re.search(r'(\d{6})-(\d{6})$', block)
    if not token:
        warnings.warn(f'Could not read date and time from block name {block}. Skipping.')
        return None, None
    block_start = datetime.strptime(token[1] + token[2], '%y%m%d%H%M%S')
    candidates = [(abs((s.start - block_start).total_seconds()), i, s)
                  for i, (_, sessions) in enumerate(sources) for s in sessions
                  if len(s.trials) >= 2 and s.start is not None]
    if not candidates or min(c[0] for c in candidates) > MAX_START_DIFFERENCE:
        warnings.warn(f'No behavior session within 30 min of block {block}. Skipping.')
        return None, None
    session = min(candidates, key=lambda c: c[:2])[2]
    return session, (session.start - block_start).total_seconds()


def _epoc(epocs, name):
    return np.asarray(epocs[name]['onset'], float), np.asarray(epocs[name]['offset'], float)


def align_trials(trials, epocs, rcod_time):
    """Add the timestamp columns to the appetitive trial table.

    Parameters
    ----------
    trials : list of dict
        Trials of the session, after :func:`~preprocessing.epsych_io.add_outcomes`.
    epocs : dict
        ``info['epocs']`` of the recording.
    rcod_time : numpy.ndarray
        End of each trial.

    Returns
    -------
    table : pandas.DataFrame
        The scalar trial fields plus ``RCod_time, Platform_onset,
        Platform_offset, Trough_onset, Trough_offset, Trial_start,
        Sound_onset, Sound_offset, Sound_ttl_refired, Abort_AM, Pellet_onset``.
    has_recorded_sound : bool
        The sound times come from a recorded TTL.
    """
    n = len(trials)
    table = trial_table(trials, scalar_columns(trials))
    plat_on, plat_off = _epoc(epocs, 'PlT_' if 'PlT_' in epocs else 'Plat')
    trou_on, trou_off = _epoc(epocs, 'TrT_' if 'TrT_' in epocs else 'Trou')

    # Platform epoc most recently started before each trial end
    entry, platform_offset = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(n):
        p = np.flatnonzero(plat_on <= rcod_time[t])
        if p.size:
            entry[t], platform_offset[t] = plat_on[p[-1]], plat_off[p[-1]]

    # A trial without its own platform entry (the animal stayed on, or entered
    # during the previous ITI) gets no Platform_onset
    shared = np.r_[False, entry[1:] == entry[:-1]]
    platform_onset = np.where(shared, np.nan, entry)
    prev_end = np.r_[-np.inf, rcod_time[:-1]]
    iti = table.ITIDur.to_numpy(float) / 1000

    # A trial ends at its RCod; its gap runs to the next platform entry or trial end
    next_trial = np.r_[rcod_time[1:], np.inf]
    for t in range(n - 2, -1, -1):
        later = platform_onset[t + 1:]
        later = later[~np.isnan(later)]
        if later.size:
            next_trial[t] = min(next_trial[t], later[0])
    platform_onset = np.where(entry < prev_end + iti, np.nan, platform_onset)

    # First trough visit after each trial, merging flickers of the beam
    trough_onset, trough_offset = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(n):
        q = np.flatnonzero((trou_on > rcod_time[t]) & (trou_on < next_trial[t]))
        if not q.size:
            continue
        last = 0
        while last < q.size - 1 and trou_on[q[last + 1]] - trou_off[q[last]] < TROUGH_MAX_GAP:
            last += 1
        trough_onset[t], trough_offset[t] = trou_on[q[0]], trou_off[q[last]]

    # Time zero: when the sound plays, or would have played on catch trials and
    # aborts. fmax ignores a missing platform entry.
    trial_start = np.fmax(entry, prev_end + iti) + table.StimDelay.to_numpy(float) / 1000
    duration = table.StimDur.to_numpy(float) / 1000
    # No sound if the animal left the platform before it was due
    predicted = np.where(platform_offset > trial_start, trial_start, np.nan)

    sound_name = 'SoT_' if 'SoT_' in epocs else None
    if sound_name is None and 'Soun' in epocs and not epocs['Soun'].get('synthetic'):
        sound_name = 'Soun'
    refired = np.zeros(n, bool)
    if sound_name:
        sound_on, sound_off = _epoc(epocs, sound_name)
        onset, offset = np.full(n, np.nan), np.full(n, np.nan)
        for t in range(n):
            s = np.flatnonzero((sound_on > prev_end[t]) & (sound_on <= rcod_time[t]))
            if not s.size:
                continue
            if not np.isnan(predicted[t]):
                i = int(np.argmin(np.abs(sound_on[s] - predicted[t])))
                if abs(sound_on[s[i]] - predicted[t]) > MAX_SOUND_ERROR:
                    continue
                chosen = s[i]
            elif shared[t]:
                chosen = s[-1]
            else:
                continue
            onset[t], offset[t] = sound_on[chosen], sound_off[chosen]

        # An overloaded circuit can switch a cut-off sound TTL back on; that pulse is dropped
        late = np.zeros(sound_on.size, bool)
        for t in np.flatnonzero(~np.isnan(onset)):
            s = np.flatnonzero((sound_on > offset[t])
                               & (np.abs(sound_off - (onset[t] + duration[t])) < LATE_PULSE_TOLERANCE))
            if s.size and sound_on[s[0]] not in onset:
                late[s[0]] = True
                refired[t] = True
        if refired.any():
            warnings.warn(f'{refired.sum()} trial(s) where {sound_name} came back on after the sound was cut off; '
                          f'extra pulse ignored. Trials: {(np.flatnonzero(refired) + 1).tolist()}')
        unused = sound_on.size - np.isin(sound_on, onset).sum() - late.sum()
        error = np.abs(onset - predicted)
        median = 1000 * np.nanmedian(error) if not np.isnan(error).all() else np.nan
        print(f'Sound from {sound_name}: {(~np.isnan(onset)).sum()} of {n} trials; median |TTL - predicted| '
              f'{median:.1f} ms; {unused} pulse(s) not assigned to a trial')
        trial_start = np.where(np.isnan(onset), trial_start, onset)
    else:
        onset, offset = predicted, predicted + duration

    table['RCod_time'] = rcod_time
    table['Platform_onset'], table['Platform_offset'] = platform_onset, platform_offset
    table['Trough_onset'], table['Trough_offset'] = trough_onset, trough_offset
    table['Trial_start'] = trial_start
    table['Sound_onset'], table['Sound_offset'] = onset, offset
    table['Sound_ttl_refired'] = refired

    # Aborts after the sound started are Abort_AM; the Abort column stays 1 for both
    abort_am = (table.Abort.to_numpy() == 1) & ~np.isnan(onset)
    table['Abort_AM'] = abort_am.astype(float)
    table.loc[abort_am, 'Outcome'] = 'Abort_AM'

    # First pellet between this trial's start and the next one's
    pellet = np.full(n, np.nan)
    if 'PeT_' in epocs:
        pellets = np.asarray(epocs['PeT_']['onset'], float)
        pellets = pellets[pellets > 0]  # an onset at 0 is the line's state at the start
        next_start = np.r_[trial_start[1:], np.inf]
        for t in range(n):
            p = pellets[(pellets >= trial_start[t]) & (pellets < next_start[t])]
            if p.size:
                pellet[t] = p[0]
        print(f'Pellets: {pellets.size} pulses; {int((~np.isnan(pellet) & (table.Hit == 1)).sum())} of '
              f'{int((table.Hit == 1).sum())} hits have one')
    table['Pellet_onset'] = pellet
    return table, sound_name is not None


def process_appetitive(block_dir, info, sources):
    """Write the timestamp files and trial table of one recording.

    Also adds to ``info['epocs']`` a ``Soun`` and/or ``RCod`` epoc marked
    ``synthetic`` when the circuit did not record them, for the dF/F plot
    (the caller saves it).

    Parameters
    ----------
    block_dir : pathlib.Path
        Block folder made by the tank step.
    info : dict
        Its metadata, with the events.
    sources : list of (pathlib.Path, list of Session)
        Output folder and sessions of each behavior folder.

    Returns
    -------
    (dict, dict) or None
        The files written (metadata ``files`` entries, relative to
        ``block_dir``) and the ``behavior`` metadata; None if the recording
        got none.
    """
    block, epocs = info['block'], info['epocs']
    session, start_difference = _find_session(sources, block)
    if session is None:
        return None
    subj, trials = session.name, session.trials
    for names in (('PlT_', 'Plat'), ('TrT_', 'Trou')):
        if not any(name in epocs for name in names):
            warnings.warn(f'{block}: TTL line {names[0]} (or {names[1]}) was not recorded, so this recording gets no '
                          f'timestamps or trial table (dF/F is still computed). TTL lines found: {list(epocs) or "none"}')
            return None

    # RCod logs each trial's response code at its end, so it must match RespCode
    resp_code = np.array([trial['RespCode'] for trial in trials], float)
    has_rcod = 'RCod' in epocs and not epocs['RCod'].get('synthetic')
    if has_rcod:
        data = np.asarray(epocs['RCod']['data'], float)
        if data.size != resp_code.size or not np.array_equal(data, resp_code):
            warnings.warn(f'{block}: RCod events ({data.size}) do not match behavior RespCode '
                          f'({resp_code.size} trials). Skipping.')
            return None
        rcod_time = np.asarray(epocs['RCod']['onset'], float)
    else:
        plat = 'PlT_' if 'PlT_' in epocs else 'Plat'
        rcod_time = estimate_trial_ends(trials, epocs[plat]['offset'])
        if rcod_time is None:
            warnings.warn(f'{block}: no RCod, and trial ends cannot be rebuilt (needs 5 matching aborts). Skipping.')
            return None

    print(f'{block}: matched {session.file.name} ({len(trials)} trials)')
    table, has_recorded_sound = align_trials(trials, epocs, rcod_time)

    info_dir = block_dir / 'Info files'
    info_dir.mkdir(exist_ok=True)
    stem = f'{subj}_{block}'
    files = {}

    def output(key, suffix):
        files[key] = f'Info files/{stem}_{suffix}.csv'
        return block_dir / files[key]

    plat = 'PlT_' if 'PlT_' in epocs else 'Plat'
    trou = 'TrT_' if 'TrT_' in epocs else 'Trou'
    write_epoc_csv(output('platform_timestamps', 'platformTimestamps'), subj, block,
                   ['Platform_onset', 'Platform_offset'], *_epoc(epocs, plat))
    write_epoc_csv(output('trough_timestamps', 'troughTimestamps'), subj, block,
                   ['Trough_onset', 'Trough_offset'], *_epoc(epocs, trou))
    if 'Cam1' in epocs:
        write_epoc_csv(output('camera_timestamps', 'cameraTimestamps'), subj, block, ['Cam_frame_onset'],
                       epocs['Cam1']['onset'])
    if 'PeT_' in epocs:
        pellets = np.asarray(epocs['PeT_']['onset'], float)
        write_epoc_csv(output('pellet_timestamps', 'pelletTimestamps'), subj, block, ['Pellet_onset'],
                       pellets[pellets > 0])

    played = table.Sound_onset.notna()
    sounds = table.loc[played, ['Sound_onset', 'Sound_offset', 'TrialType']]
    sounds.insert(0, 'behav_sessions_id', block)
    sounds.insert(0, 'Subj_id', subj)
    write_table(output('sound_timestamps', 'soundTimestamps'), sounds)

    table['Subj_id'], table['behav_sessions_id'] = subj, block
    write_table(output('trial_info', 'trialInfo'), table)

    if not has_recorded_sound:
        epocs['Soun'] = {'onset': sounds.Sound_onset.tolist(), 'offset': sounds.Sound_offset.tolist(),
                         'data': [1.0] * len(sounds), 'synthetic': True}
    if not has_rcod:
        epocs['RCod'] = {'onset': rcod_time.tolist(), 'offset': np.r_[rcod_time[1:], np.inf].tolist(),
                         'data': resp_code.tolist(), 'synthetic': True}
    return files, {'epsych_file': str(session.file), 'subject': subj, 'trials': len(table),
                   'matched_by': 'closest start time',
                   'start_difference': round(start_difference, 1),  # s, ePsych start minus block start
                   'sound_times': 'sound TTL' if has_recorded_sound else 'predicted (no sound TTL)',
                   'trial_ends': 'RCod TTL' if has_rcod else 'rebuilt from ePsych computerTimestamp'}
