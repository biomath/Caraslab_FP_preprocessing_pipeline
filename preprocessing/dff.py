"""dF/F of one recording block; replaces ``caraslab_preprocess_FPdata.m``.

Default steps (preset ``'keevers2025_detrended_fit'``): cut to the selected
time ranges, 3 Hz low-pass of each range, airPLS baseline of each channel per
range, robust fit of the detrended 405 onto the detrended 465, then
``dF/F = (465 - F) / F`` with ``F = 465 baseline + fit`` (in mV). Writes
``<subj>_<block>_dff.csv`` and ``<subj>_<block>_trialPlot.pdf``, and records
them, the time ranges and the settings used in the block's metadata.

Other methods can be chosen with the options of :func:`compute_dff`, most
easily through :data:`DFF_PRESETS`:

``'keevers2025_detrended_fit'`` (default)
    Our modification of ``'keevers2025'``, not a published method. The 405
    slope is fitted on the airPLS-detrended channels, so that fast shared
    changes (movement) set it rather than slow drift; the fit is then put back
    on the 465's mV scale on top of the 465's own airPLS baseline (its lower
    envelope), and dF/F is taken against that. Differs from ``'caraslab'``
    only in filtering each time range after cutting it, and in dividing by
    this time-varying baseline instead of a constant SD, which corrects event
    size for photobleaching. The output is dF/F itself: scaling to put
    sessions and animals on one scale is done per session in the analysis
    (``TRIAL_NORMALIZATION='baseline_nullZ'``, from pre-sound baselines), not
    here. ``normalize='null_z'`` divides by the root mean square of the whole
    session instead, as the paper suggests. With ``subtract_405=False``,
    ``F`` is the 465 baseline alone.
``'ratio'``
    Ratiometric, no fit between the channels: per time range, 3 Hz low-pass
    of each channel, ``R = 465 / 405``, ``R0`` = airPLS baseline of ``R``,
    ``dF/F = R / R0 - 1``; equivalently ``(465 - F) / F`` with
    ``F = R0 * 405``, the 405 scaled by a slowly varying factor. Both channels
    collect the same GCaMP emission, so movement that changes the light path
    changes them by the same percentage and cancels in the ratio at every
    sample, however fast. For indicators whose 405-excited fluorescence falls
    as calcium rises (jGCaMP8: 405 nm is on the calcium-free side of its
    excitation isosbestic point, around 435-440 nm; Zhang et al. 2023,
    Extended Data Fig. 5), the dip adds to the 465 rise instead of being
    fitted away, so the 405 needs no isosbestic assumption. Assumes movement
    is a shared percentage change in both channels and that light not coming
    from the tissue (patch-cord autofluorescence, detector offset) is small;
    does not remove blood-absorption changes, which differ between 405 and
    465. Carries the 405's full noise.
``'caraslab'``
    The MATLAB pipeline: 3 Hz low-pass, cut to the time ranges, airPLS
    baseline per range, standardize, robust fit of 405 onto 465, subtract.
    The result is a detrended dF in SD units (Martianova et al. 2019, with a
    robust fit), not a ratio. Reproduces MATLAB's output.
``'keevers2025'``
    Keevers & Jean-Richard-dit-Bressel (2025, Neurophotonics 12:025003):
    cut to the time ranges first, 3 Hz low-pass, robust fit (Tukey bisquare,
    tuning constant 1.4) of the raw 405 onto the raw 465, then
    ``dF/F = (465 - fit) / fit``, divided by its null-Z (root mean square
    around 0). No airPLS: the paper finds that detrending or standardizing
    before dF/F undoes its correction of photobleaching.
``'guppy'``
    GuPPy 2.0 defaults: per time range, 100-sample moving average, robust
    fit with tuning constant 4.685, ``100 * (465 - fit) / fit`` (%dF/F),
    then a z-score over the whole session. GuPPy fits with statsmodels
    ``RLM``; :func:`~preprocessing.signal_processing.robust_fit` adds
    MATLAB's leverage correction, which changes nothing that matters on
    recordings of thousands of samples.

dF/F made with different methods must not be mixed in one analysis.
"""
import gc
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from matplotlib import style
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from preprocessing.epocs import TTL_EVENTS, select_events
from preprocessing.signal_processing import (airpls, lowpass, moving_average, null_z, ols_fit, robust_fit,
                                              standardize)
from preprocessing.tables import write_table
from preprocessing.tank_io import load_info, save_info, subject_from_tank  # noqa: F401 (subject_from_tank used by callers)
from preprocessing.trange_selector import select_tranges

AIRPLS_DEFAULTS = dict(lam=1e8, order=1, wep=0.1, p=0.0, itermax=50)

# Options of compute_dff; see the module docstring
DFF_PRESETS = {
    'caraslab': dict(method='detrended_dF', smoothing='butterworth', cutoff=3.0, window=100,
                     filter_within_ranges=False, fit='irls', tune=1.4, fit_per_range=False,
                     normalize='none', percent=False, fit_on='signal'),
    'keevers2025': dict(method='dff', smoothing='butterworth', cutoff=3.0, window=100,
                        filter_within_ranges=True, fit='irls', tune=1.4, fit_per_range=False,
                        normalize='null_z', percent=False, fit_on='signal'),
    'keevers2025_detrended_fit': dict(method='dff', smoothing='butterworth', cutoff=3.0, window=100,
                                      filter_within_ranges=True, fit='irls', tune=1.4, fit_per_range=False,
                                      normalize='none', percent=False, fit_on='detrended'),
    # fit, tune, fit_per_range and fit_on are not used by method='ratio'
    'ratio': dict(method='ratio', smoothing='butterworth', cutoff=3.0, window=100,
                  filter_within_ranges=True, fit='irls', tune=1.4, fit_per_range=False,
                  normalize='none', percent=False, fit_on='signal'),
    'guppy': dict(method='dff', smoothing='moving_average', cutoff=3.0, window=100,
                  filter_within_ranges=True, fit='irls', tune=4.685, fit_per_range=True,
                  normalize='zscore', percent=True, fit_on='signal'),
}
DEFAULT_PRESET = 'keevers2025_detrended_fit'


def resolve_dff_settings(spec=None):
    """The options of :func:`compute_dff` given a preset name, a dict or None.

    A dict may name a ``'preset'`` (default :data:`DEFAULT_PRESET`) and
    override any of its options, e.g. ``{'normalize': 'null_z'}``.
    """
    if spec is None:
        spec = {}
    elif isinstance(spec, str):
        spec = {'preset': spec}
    spec = dict(spec)
    preset = spec.pop('preset', DEFAULT_PRESET)
    if preset not in DFF_PRESETS:
        raise ValueError(f'Unknown dF/F preset {preset!r}; choose from {list(DFF_PRESETS)}')
    unknown = set(spec) - set(DFF_PRESETS[preset])
    if unknown:
        raise KeyError(f'Unknown dF/F options {sorted(unknown)}; known: {sorted(DFF_PRESETS[preset])}')
    return {'preset': preset, **DFF_PRESETS[preset], **spec}


def read_tranges(config_dir):
    """Read time ranges saved earlier in a block folder.

    Looks in the block's metadata (this pipeline), then ``config.json``
    (earlier versions of it), then ``config.mat`` (MATLAB).

    Returns
    -------
    list of [float, float] or None
        None if none of them records time ranges.
    """
    config_dir = Path(config_dir)
    info = load_info(config_dir, events=False)
    if info is not None and info.get('dff'):
        return info['dff']['tranges']
    if (config_dir / 'config.json').is_file():
        with open(config_dir / 'config.json', encoding='utf-8') as f:
            return json.load(f).get('tranges')
    if (config_dir / 'config.mat').is_file():
        ops = sio.loadmat(config_dir / 'config.mat', squeeze_me=True, struct_as_record=False)['ops']
        if not hasattr(ops, 'tranges'):
            return None
        value = ops.tranges
        # one range loads as a numeric vector, several as an object array
        ranges = np.vstack(list(value)) if value.dtype == object else np.reshape(value, (-1, 2))
        return ranges.astype(float).tolist()
    return None


def detect_led_onset(main, time, fs, tranges):
    """Time ranges from the LED onset, for use without manual selection.

    A start of 0 is replaced by 10 s after the first jump in the second
    difference larger than its mean + 20 SD. Every range runs to the end of
    the recording.
    """
    result = []
    for start, _ in tranges:
        if start == 0:
            curvature = np.diff(main, 2)
            crossing = np.flatnonzero(curvature > curvature.mean() + 20 * curvature.std(ddof=1))
            if not crossing.size:
                raise ValueError('LED onset not found; select the time ranges manually')
            index = np.floor(crossing[0] + 1 + fs * 10)
            if index / fs >= time.max():
                raise ValueError(f'LED onset found at {(crossing[0] + 1) / fs:.1f} s, less than 10 s before '
                                 f'the end of the recording ({time.max():.1f} s); select the time ranges manually')
        else:
            index = max(1, np.floor(start * fs))
        result.append([round(float(index / fs), 4), float(time.max())])
    return result


def _smooth(x, fs, options, pad_start):
    if options['smoothing'] == 'butterworth':
        return lowpass(x, fs, options['cutoff'], pad_start=pad_start)
    if options['smoothing'] == 'moving_average':
        return moving_average(x, int(options['window']))
    if options['smoothing'] == 'none':
        return np.asarray(x, dtype=float)
    raise ValueError(f"smoothing must be 'butterworth', 'moving_average' or 'none', not {options['smoothing']!r}")


def compute_dff(time, raw_main, raw_iso, tranges, airpls_settings=None, tune=None, subtract_405=True,
                dff_settings=None):
    """dF/F from the raw channels.

    Parameters
    ----------
    time, raw_main, raw_iso : array_like
        Time (s), 465 nm and 405 nm signals of the whole recording.
    tranges : list of [float, float]
        Time ranges to keep, in output order. They must not overlap. An end of
        ``inf`` means the end of the recording.
    airpls_settings : dict, optional
        Overrides of :data:`AIRPLS_DEFAULTS` (methods that use airPLS:
        ``method='detrended_dF'`` or ``fit_on='detrended'``).
    tune : float, optional
        Bisquare tuning constant of the 405 fit; overrides the one in
        ``dff_settings``.
    subtract_405 : bool, optional
        Subtract the fitted 405 nm signal. If False, the 465 is used alone:
        with ``method='detrended_dF'`` its detrended, standardized signal;
        with ``fit_on='detrended'`` dF/F against its own airPLS baseline.
        Not possible with ``method='dff', fit_on='signal'``.
    dff_settings : str or dict, optional
        A preset of :data:`DFF_PRESETS` or a dict of options (see
        :func:`resolve_dff_settings`). The options:

        ``method``
            ``'detrended_dF'``: airPLS baseline subtracted from each channel
            per range, both standardized, ``465 - fit``.
            ``'dff'``: ``(465 - fit) / fit`` on the filtered signals in mV.
            ``'ratio'``: no fit; ``R = 465 / 405`` per range, ``R0`` its
            airPLS baseline, ``dF/F = R / R0 - 1`` (``Ch405_fit`` holds
            ``R0 * 405``, the control in the 465's mV). Ignores ``fit``,
            ``tune``, ``fit_per_range`` and ``fit_on``.
        ``smoothing``
            ``'butterworth'`` (3rd order, ``cutoff`` Hz, zero-phase),
            ``'moving_average'`` (``window`` samples, zero-phase) or ``'none'``.
        ``filter_within_ranges``
            Filter each time range after cutting it out (True) or the whole
            recording before (False, as MATLAB did).
        ``fit``
            ``'irls'`` (Tukey bisquare with tuning constant ``tune``) or
            ``'ols'``.
        ``fit_per_range``
            Fit each time range on its own (as GuPPy does) instead of once
            on all of them.
        ``normalize``
            Applied to the result over the whole session: ``'none'``,
            ``'zscore'`` (mean and population SD, as GuPPy) or ``'null_z'``
            (root mean square around 0).
        ``percent``
            Multiply dF/F by 100 (``method='dff'`` only).
        ``fit_on``
            ``'signal'``: fit the 405 to the 465 as they are (after
            filtering). ``'detrended'`` (``method='dff'`` only): remove each
            channel's airPLS baseline per range, fit the detrended 405 to the
            detrended 465, and use ``465 baseline + fit`` as the fitted
            control, in mV.

    Returns
    -------
    table : pandas.DataFrame
        ``Time, Ch465_mV, Ch405_mV, Ch405_fit, Ch465_dff`` within the ranges.
        With ``'detrended_dF'`` the two channel columns are baseline-corrected
        and standardized; with ``'dff'`` they are the filtered signals in mV.
    details : dict
        Filtered signals, baselines, ranges used, fit coefficients (one row
        per range if fit per range) and the options used.
    """
    options = resolve_dff_settings(dff_settings)
    if tune is not None:
        options['tune'] = tune
    method = options['method']
    if method not in ('detrended_dF', 'dff', 'ratio'):
        raise ValueError(f"method must be 'detrended_dF', 'dff' or 'ratio', not {method!r}")
    if method == 'ratio' and not subtract_405:
        raise ValueError("subtract_405=False is not possible with method='ratio', which divides by the 405; "
                         "for the 465 alone use preset 'keevers2025_detrended_fit' with subtract_405=False")
    if method == 'dff' and options['fit_on'] == 'signal' and not subtract_405:
        raise ValueError("subtract_405=False needs fit_on='detrended' or method='detrended_dF': "
                         "with fit_on='signal' dF/F is defined by the fitted 405")
    if method == 'detrended_dF' and options['percent']:
        raise ValueError("percent=True needs method='dff': the detrended dF is in SD units")
    if options['fit'] not in ('irls', 'ols'):
        raise ValueError(f"fit must be 'irls' or 'ols', not {options['fit']!r}")
    if options['fit_on'] not in ('signal', 'detrended'):
        raise ValueError(f"fit_on must be 'signal' or 'detrended', not {options['fit_on']!r}")
    detrend_for_fit = method == 'dff' and options['fit_on'] == 'detrended'
    if options['normalize'] not in ('none', 'zscore', 'null_z'):
        raise ValueError(f"normalize must be 'none', 'zscore' or 'null_z', not {options['normalize']!r}")

    time = np.asarray(time, float)
    raw_main, raw_iso = np.asarray(raw_main, float), np.asarray(raw_iso, float)
    fs = 1 / np.mean(np.diff(time))
    within = options['filter_within_ranges']
    if within:  # for the plot only
        main, iso = raw_main, raw_iso
    else:
        main, iso = _smooth(raw_main, fs, options, False), _smooth(raw_iso, fs, options, False)
    channel_airpls = method == 'detrended_dF' or detrend_for_fit  # baseline of each channel
    uses_airpls = channel_airpls or method == 'ratio'
    settings = {**AIRPLS_DEFAULTS, **(airpls_settings or {})} if uses_airpls else None

    # An end within one sample of the recording's end means "to the end": MATLAB
    # stored that time in single precision, which can fall just short of it.
    end = float(time.max())
    tranges = [[float(lo), end if hi > end - 1 / fs else float(hi)] for lo, hi in tranges]
    ordered = sorted(tranges)
    if any(next_range[0] <= previous[1] for previous, next_range in zip(ordered, ordered[1:])):
        raise ValueError(f'Time ranges overlap: {tranges}')

    kept, pieces, baselines = [], {'main': [], 'iso': []}, {'main': [], 'iso': []}
    for lo, hi in tranges:
        index = np.flatnonzero((time >= lo) & (time <= hi))
        if index.size < 2:
            raise ValueError(f'Time range {[lo, hi]} holds no data')
        kept.append(index)
        for name, signal in (('main', main), ('iso', iso)):
            piece = _smooth(signal[index], fs, options, True) if within else signal[index]
            if channel_airpls:
                flat, baseline = airpls(piece, **settings)
                baselines[name].append(baseline)
                if method == 'detrended_dF':
                    piece = flat
            pieces[name].append(piece)
    lengths = [index.size for index in kept]
    kept = np.concatenate(kept)
    if within:  # the filtered signal where it was filtered, for the plot
        main, iso = np.full(time.size, np.nan), np.full(time.size, np.nan)
        main[kept], iso[kept] = np.concatenate(pieces['main']), np.concatenate(pieces['iso'])

    main_kept, iso_kept = np.concatenate(pieces['main']), np.concatenate(pieces['iso'])
    if method == 'detrended_dF':
        main_kept, iso_kept = standardize(main_kept), standardize(iso_kept)
    if detrend_for_fit:
        base_main, base_iso = np.concatenate(baselines['main']), np.concatenate(baselines['iso'])
        fit_x, fit_y = iso_kept - base_iso, main_kept - base_main
    else:
        fit_x, fit_y = iso_kept, main_kept

    def fit_one(x, y):
        return robust_fit(x, y, options['tune']) if options['fit'] == 'irls' else ols_fit(x, y)

    ratio_baseline = None
    if method == 'ratio':
        if np.any(iso_kept <= 0):
            raise ValueError('The filtered 405 signal reaches 0 or below, so the 465/405 ratio is undefined')
        bounds = np.cumsum([0] + lengths)
        ratio_baseline = np.concatenate([airpls(main_kept[a:b] / iso_kept[a:b], **settings)[1]
                                         for a, b in zip(bounds[:-1], bounds[1:])])
        fit = ratio_baseline * iso_kept  # the control in the 465's mV: (465 - fit) / fit = R / R0 - 1
        coefficients = np.empty((0, 2))
    elif options['fit_per_range']:
        bounds = np.cumsum([0] + lengths)
        fits = [fit_one(fit_x[a:b], fit_y[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
        fit = np.concatenate([f for f, _ in fits])
        coefficients = np.array([c for _, c in fits])
    else:
        fit, coefficients = fit_one(fit_x, fit_y)
    if detrend_for_fit:
        # back on the 465's mV scale; without the 405, the control is the 465's own baseline
        fit = base_main + fit if subtract_405 else base_main.copy()

    if method in ('dff', 'ratio'):
        if np.any(fit <= 0):
            raise ValueError('The fitted 405 signal reaches 0 or below, so dF/F is undefined; '
                             'check the recording or use method="detrended_dF"')
        signal = (main_kept - fit) / fit * (100 if options['percent'] else 1)
    else:
        signal = main_kept - fit if subtract_405 else main_kept
    if options['normalize'] == 'zscore':
        signal = (signal - signal.mean()) / signal.std()
    elif options['normalize'] == 'null_z':
        signal = null_z(signal)

    table = pd.DataFrame({'Time': time[kept], 'Ch465_mV': main_kept, 'Ch405_mV': iso_kept,
                          'Ch405_fit': fit, 'Ch465_dff': signal})
    details = dict(fs=fs, tranges=tranges, airpls=settings, options=options, coefficients=coefficients,
                   subtract_405=bool(subtract_405),
                   kept=kept, main=main, iso=iso, raw_main=raw_main, raw_iso=raw_iso,
                   baseline_main=np.concatenate(baselines['main']) if baselines['main'] else None,
                   baseline_iso=np.concatenate(baselines['iso']) if baselines['iso'] else None,
                   baseline_ratio=ratio_baseline)
    return table, details


NEGATIVE_405_SLOPE_FLAG = ('405 fit slope is negative (405 anticorrelated with 465): the 405 carries more inverted '
                           'calcium signal than movement, so the fit removes real signal; 405 LED power possibly '
                           'too high. Check the LED settings, and consider the ratio preset for this session.')


def fit_slope_flag(details):
    """A warning message if any 405-to-465 fit slope is negative, else None.

    A negative slope means the 405 is dominated by calcium-dependent
    (inverted) fluorescence rather than by movement shared with the 465, as
    seen in GCaMP8 recordings; subtracting that fit adds calcium signal back
    with the wrong sign. Not checked when no fit is made (ratio preset, or the
    405 not subtracted).
    """
    if details['options']['method'] == 'ratio' or not details['subtract_405']:
        return None
    slopes = np.atleast_2d(details['coefficients'])[:, 1]
    return NEGATIVE_405_SLOPE_FLAG if np.any(slopes < 0) else None


def plot_dff(path, time, table, details, epocs, title=''):
    """Save the diagnostic plot: raw signals, baselines, 405 fit and dF/F with events."""
    _draw_dff(path, time, table, details, epocs, title)
    # A figure holds reference cycles, so the plotted signals (~0.6 GB for a 15 min recording)
    # would stay in memory until the next garbage collection, piling up over the blocks of a run
    gc.collect()


@style.context('default')  # same plot whatever the notebook's settings
def _draw_dff(path, time, table, details, epocs, title):
    green, purple = (0, 128 / 255, 0), (179 / 255, 0, 179 / 255)
    fig = Figure(figsize=(11, 12))
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(4, 2)
    line = dict(linewidth=0.6, rasterized=True)

    ax = fig.add_subplot(grid[0, :])
    ax.plot(time, details['iso'], color=purple, label='405 nm', **line)
    ax.plot(time, details['main'], color=green, label='465 nm', **line)
    for lo, hi in details['tranges']:
        ax.axvspan(lo, hi, alpha=0.05, color=(0, 0, 0.6))
    ax.set(title=f'{title} raw recording (filtered)', ylabel='mV')
    ax.legend(loc='upper right')

    t = table.Time.to_numpy()
    options = details['options']
    detrended = options['method'] == 'detrended_dF'
    sub = grid[1, :].subgridspec(2, 2, hspace=0.15, wspace=0.25)
    for row, (name, column, color) in enumerate((('main', 'Ch465_mV', green), ('iso', 'Ch405_mV', purple))):
        ax = fig.add_subplot(sub[row, 0])
        ax.plot(t, details[name][details['kept']], color=color, **line)
        if details['baseline_' + name] is not None:
            ax.plot(t, details['baseline_' + name], color='black', linewidth=0.8)
        ax.set(ylabel='mV', title=('Baseline fit' if details['baseline_main'] is not None
                                   else 'Filtered, within time ranges') if row == 0 else '')
        ax.tick_params(labelbottom=row == 1)
        ax = fig.add_subplot(sub[row, 1])
        if detrended:
            ax.plot(t, table[column], color=color, **line)
            ax.set(ylabel='AU', title='Baseline corrected' if row == 0 else '')
        else:  # no baseline correction: show the raw signal of the whole recording instead
            ax.plot(time, details['raw_' + name], color=color, **line)
            ax.set(ylabel='mV', title='Unfiltered' if row == 0 else '')
        ax.tick_params(labelbottom=row == 1)

    ax = fig.add_subplot(grid[2, :])
    ax.plot(t, table.Ch405_fit, color=purple, **line)
    ax.plot(t, table.Ch465_mV, color=green, **line)
    if options['method'] == 'ratio':
        ax.set(title='Control: 405 x slow baseline of 465/405 (no fit)', ylabel='mV')
    else:
        slopes = np.atleast_2d(details['coefficients'])[:, 1]
        unused = '' if details['subtract_405'] else '; not used: control is the 465 baseline'
        # the trace drawn is the fitted 405 (405 x slope): with a negative slope it is the 405 upside down
        flag = (' - NEGATIVE SLOPE: fitted 405 is the 405 flipped; 405 LED possibly too high'
                if fit_slope_flag(details) else '')
        ax.set(title=f'405 fit onto 465 ({options["fit"].upper()}, slope '
                     f'{", ".join(f"{s:.3f}" for s in slopes)}{unused}){flag}', ylabel='AU' if detrended else 'mV')
        if flag:
            ax.title.set_color('#c62828')

    ax = fig.add_subplot(grid[3, :])
    found = {}
    for spec in TTL_EVENTS:
        onsets, offsets = select_events(epocs, spec)
        offsets = np.where(np.isfinite(offsets), offsets, t[-1])  # recording can end mid-event
        for onset, offset in zip(onsets, offsets):
            handle = ax.axvspan(onset, offset, color=spec['color'], alpha=0.5, linewidth=0)
            found[f'{spec["label"]} ({spec["epoc"]})'] = handle
    if not found:
        warnings.warn(f'{title}: no TTL events to mark on the dF/F plot (none of preprocessing.epocs.TTL_EVENTS). '
                      f'TTL lines found: {list(epocs) or "none"}')
    ax.plot(t, table.Ch465_dff, color=green, **line)
    if detrended:
        label = 'dF (405-subtracted, baseline-corrected)'
    else:
        label = '%dF/F' if options['percent'] else 'dF/F'
    label += {'none': '', 'zscore': ', z-scored', 'null_z': ', null-Z'}[options['normalize']]
    ax.set(title=f'{label} [{options["preset"]}]' + ('' if found else ' - NO TTL EVENTS FOUND'),
           xlabel='Time (s)', ylabel=label.split(' (')[0])
    if found:
        ax.legend(found.values(), found.keys(), loc='upper right', fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=300)


def process_block(block_dir, tranges=None, use_saved_tranges=True, saved_tranges_dir=None,
                  select_manually=True, airpls_settings=None, subtract_405=True, make_plot=True,
                  dff_settings=None):
    """Compute and save dF/F for one block folder made by the tank step.

    ``dff_settings`` chooses the method (a preset of :data:`DFF_PRESETS` or a
    dict of :func:`compute_dff` options); it is recorded in the metadata. A
    rerun with another method overwrites the ``_dff.csv``.

    The time ranges come from the first of these that applies:

    1. ``tranges``, if given;
    2. if ``use_saved_tranges``: those saved in ``block_dir``, then in
       ``saved_tranges_dir`` (a block folder of an earlier MATLAB run);
    3. if ``select_manually``: a window where you click them;
    4. LED onset detection (:func:`detect_led_onset`).

    Returns
    -------
    pathlib.Path or None
        The ``_dff.csv`` written, or None if the block was skipped.
    """
    block_dir = Path(block_dir)
    block = block_dir.name
    raw_file = block_dir / f'{block}_rawRecording.csv'
    info = load_info(block_dir)
    if info is None or not raw_file.is_file():
        warnings.warn(f'{block}: no raw recording; run the tank step first. Skipping.')
        return None
    raw = pd.read_csv(raw_file)
    time = raw.Time.to_numpy()

    source = 'given'
    if tranges is None and use_saved_tranges:
        tranges, source = read_tranges(block_dir), 'saved in this block folder'
        if tranges is None and saved_tranges_dir is not None:
            tranges, source = read_tranges(saved_tranges_dir), f'saved in {saved_tranges_dir}'
    if tranges is None:
        fs = 1 / np.mean(np.diff(time))
        main, iso = lowpass(raw.Ch465_mV, fs), lowpass(raw.Ch405_mV, fs)
        if select_manually:
            tranges, source = select_tranges(time, iso, main, title=block), 'selected by hand'
            if tranges is None:
                warnings.warn(f'{block}: no time range selected. Skipping.')
                return None
        else:
            tranges, source = detect_led_onset(main, time, fs, [[0, np.inf]]), 'LED onset detection'

    table, details = compute_dff(time, raw.Ch465_mV, raw.Ch405_mV, tranges,
                                 airpls_settings=airpls_settings, subtract_405=subtract_405,
                                 dff_settings=dff_settings)

    stem = f'{info["subject"]}_{block}'
    write_table(block_dir / f'{stem}_dff.csv', table)
    info['files']['dff'] = f'{stem}_dff.csv'
    info['files'].pop('plot', None)
    if make_plot:
        info['files']['plot'] = f'{stem}_trialPlot.pdf'
    info['dff'] = {'tranges': details['tranges'], 'tranges_source': source, 'airPLS': details['airpls'],
                   'subtract_405': bool(subtract_405), 'method': details['options'],
                   'fit_405': np.asarray(details['coefficients'], float).tolist()}
    flag = fit_slope_flag(details)
    info['dff']['flags'] = [flag] if flag else []
    if flag:
        warnings.warn(f'{block}: {flag}')
    # saved before plotting, so that a plot error does not lose ranges selected by hand
    save_info(block_dir, {key: value for key, value in info.items() if key != 'epocs'})
    if make_plot:
        plot_dff(block_dir / info['files']['plot'], time, table, details, info['epocs'], title=block)
    return block_dir / info['files']['dff']
