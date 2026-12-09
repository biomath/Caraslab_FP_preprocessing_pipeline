"""Repair trial onsets when ePsych and Synapse drifted apart (``detect_ePsych_drift.m``).

Seen when the circuit sent one extra (phantom) trial TTL, shifting the
following onsets by about 1 s.
"""
import warnings

import numpy as np

from preprocessing.epsych_io import datevec_to_datetime

VIOLATION_THRESHOLD = 1.0  # s
MAX_ATTEMPTS = 5


def repair_drift(computer_timestamps, onsets, offsets, trial_onsets, trial_offsets, name=''):
    """Remove a phantom TTL if the onsets disagree with the computer clock.

    Parameters
    ----------
    computer_timestamps : sequence
        ``ComputerTimestamp`` of each trial.
    onsets, offsets : numpy.ndarray
        Current onsets and offsets, one per trial.
    trial_onsets, trial_offsets : numpy.ndarray
        All recorded trial TTLs.
    name : str, optional
        Block name, for messages.

    Returns
    -------
    onsets, offsets : numpy.ndarray
        Repaired values. They can be shorter than the input, in which case the
        trials at the end have no TTL.
    """
    first = datevec_to_datetime(computer_timestamps[0])
    computer = np.array([(datevec_to_datetime(v) - first).total_seconds() for v in computer_timestamps])
    for _ in range(MAX_ATTEMPTS):
        delta = np.diff(computer[:onsets.size]) - np.diff(onsets)
        late = np.flatnonzero(delta > VIOLATION_THRESHOLD)
        if not late.size:
            return onsets, offsets
        phantom = late[0] + 1
        warnings.warn(f'{name}: ePsych and recording clocks drifted; removing TTL {phantom + 1}')
        onsets, offsets = np.delete(trial_onsets, phantom), np.delete(trial_offsets, phantom)
        n = min(len(computer), onsets.size)
        onsets, offsets = onsets[:n], offsets[:n]
    warnings.warn(f'{name}: drift could not be fixed. Check this recording.')
    return onsets, offsets
