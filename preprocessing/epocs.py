"""Select events (epocs) from session metadata; replaces ``caraslab_select_epoc_events.m``."""
import numpy as np

_GREY, _ORANGE, _GREEN = (163 / 255, 163 / 255, 194 / 255), (230 / 255, 159 / 255, 0), (0, 158 / 255, 115 / 255)
_RED, _BLUE = (184 / 255, 51 / 255, 106 / 255), (66 / 255, 122 / 255, 161 / 255)


def _event(epoc, label, color, data_value=None, after=None, after_bit=None, duration=None):
    return dict(epoc=epoc, label=label, color=color, data_value=data_value, after=after,
                after_bit=after_bit, duration=duration)


# Events shaded on the dF/F plot; later entries are drawn on top.
# Newer appetitive circuits renamed Soun/Trou to SoT_/TrT_.
TTL_EVENTS = (
    _event('TTyp', 'AM trial', _GREY, data_value=0),
    _event('STTL', 'AM trial', _GREY),
    _event('STL_', 'AM trial', _GREY),
    _event('Soun', 'Sound', _GREY),
    _event('SoT_', 'Sound', _GREY),
    _event('Trou', 'Trough after sound', _ORANGE, after='Soun', duration=1),
    _event('TrT_', 'Trough after sound', _ORANGE, after='SoT_', duration=1),
    _event('Trou', 'Trough after CR', _GREEN, after='RCod', after_bit=3, duration=1),
    _event('TrT_', 'Trough after CR', _GREEN, after='RCod', after_bit=3, duration=1),
    _event('LTR_', 'L trough', _RED),
    _event('RTR_', 'R trough', _BLUE),
)


def select_events(epocs, spec):
    """Return the onsets and offsets of one entry of :data:`TTL_EVENTS`.

    Parameters
    ----------
    epocs : dict
        ``info['epocs']`` of the session metadata.
    spec : dict
        ``epoc``: name of the epoc. ``data_value``: keep events with this data
        value. ``after``: keep only the first event after each onset of this
        epoc (and before its next onset). ``after_bit``: only use ``after``
        events whose data has this bit set (bit 1 is the lowest).
        ``duration``: replace offsets by onset + duration.

    Returns
    -------
    onsets, offsets : numpy.ndarray
        Empty if the epoc (or the ``after`` epoc) was not recorded.
    """
    after = spec.get('after')
    if spec['epoc'] not in epocs or (after and after not in epocs):
        return np.array([]), np.array([])

    epoc = epocs[spec['epoc']]
    onsets, offsets = np.asarray(epoc['onset'], float), np.asarray(epoc['offset'], float)

    if spec.get('data_value') is not None:
        keep = np.asarray(epoc['data'], float) == spec['data_value']
        onsets, offsets = onsets[keep], offsets[keep]

    if after:
        anchors = np.asarray(epocs[after]['onset'], float)
        next_anchor = np.r_[anchors[1:], np.inf]
        use = np.ones(anchors.size, bool)
        if spec.get('after_bit') is not None:
            use = ((np.asarray(epocs[after]['data'], float).astype(int) >> (spec['after_bit'] - 1)) & 1) == 1
        keep = np.zeros(onsets.size, bool)
        for a in np.flatnonzero(use):
            first = np.flatnonzero((onsets > anchors[a]) & (onsets < next_anchor[a]))
            if first.size:
                keep[first[0]] = True
        onsets, offsets = onsets[keep], offsets[keep]

    if spec.get('duration') is not None:
        offsets = onsets + spec['duration']
    return onsets, offsets
