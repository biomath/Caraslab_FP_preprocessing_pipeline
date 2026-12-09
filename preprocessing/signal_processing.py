"""Signal processing for fiber photometry traces, translated from the MATLAB preprocessing pipeline."""
import numpy as np
from scipy.linalg import solveh_banded
from scipy.signal import butter, filtfilt, lfilter
from scipy.sparse import eye


def lowpass(x, fs, cutoff=3.0, pad_start=False):
    """Zero-phase low-pass filter, the same steps as ``doublefilter_FPdata.m``.

    A third-order Butterworth filter is run forward and then backward, each
    time from a zero initial state, after padding the end with 5 s of the last
    sample. ``scipy.signal.sosfiltfilt`` handles the ends differently, so it is
    not used.

    Parameters
    ----------
    x : array_like
        1-D signal.
    fs : float
        Sampling rate in Hz.
    cutoff : float, optional
        Cutoff frequency in Hz.
    pad_start : bool, optional
        Also pad the start with 5 s of the first sample. MATLAB did not, so the
        first second or so rises from 0; that is harmless for a whole recording
        whose start is cut off afterwards, but not for a piece that is kept.

    Returns
    -------
    numpy.ndarray
        Filtered signal, same length as ``x``.
    """
    x = np.asarray(x, dtype=float)
    b, a = butter(3, cutoff / fs * 2)
    n_pad = int(5 * fs)
    front = np.full(n_pad, x[0]) if pad_start else np.empty(0)
    padded = np.r_[front, x, np.full(n_pad, x[-1])]
    return lfilter(b, a, lfilter(b, a, padded)[::-1])[::-1][front.size:front.size + x.size]


def moving_average(x, window=100):
    """Moving average run forward and backward, as GuPPy smooths its signals.

    ``scipy.signal.filtfilt`` with ``b = ones(window) / window``, ``a = 1``
    and its default odd padding of ``3 * window`` samples.

    Parameters
    ----------
    x : array_like
        1-D signal, longer than ``3 * window`` samples.
    window : int, optional
        Window in samples (GuPPy's ``filter_window``; 100 suits ~1 kHz).
        0 returns ``x`` unchanged.
    """
    x = np.asarray(x, dtype=float)
    if not window:
        return x
    if x.size <= 3 * window:
        raise ValueError(f'{x.size} samples is too short for a moving average of {window} samples '
                         f'(more than {3 * window} needed)')
    return filtfilt(np.ones(window) / window, 1, x)


def ols_fit(iso, signal):
    """Fit ``signal = intercept + slope * iso`` by ordinary least squares (``np.polyfit``).

    Returns the same as :func:`robust_fit`.
    """
    slope, intercept = np.polyfit(iso, signal, 1)
    return intercept + slope * np.asarray(iso, dtype=float), np.array([intercept, slope])


def null_z(x):
    """Divide by the root mean square deviation from 0 (null-Z), without centering.

    Keevers & Jean-Richard-dit-Bressel (2025) recommend this over a standard
    z-score after a robust fit, as it keeps the baseline the fit found at 0
    instead of moving the mean there.
    """
    x = np.asarray(x, dtype=float)
    return x / np.sqrt(np.sum(x ** 2) / (x.size - 1))


def robust_fit(iso, signal, tune=1.4, max_iterations=50):
    """Fit ``signal = intercept + slope * iso`` by iteratively reweighted least squares.

    This is the calculation of ``IRLS_dFF.m``, that is of MATLAB's
    ``robustfit(iso, signal, 'bisquare', tune, 'on')``. Starting from ordinary
    least squares, each iteration down-weights large residuals with Tukey's
    bisquare function and refits, until the coefficients stop changing. As in
    MATLAB, residuals are first corrected for leverage, and their spread is the
    median absolute residual (leaving out the smallest one) divided by 0.6745.

    ``statsmodels`` ``RLM`` is not used: it has no leverage correction and
    differed from MATLAB by up to 0.0014 SD on a test recording.

    Parameters
    ----------
    iso : array_like
        Isosbestic (405 nm) signal.
    signal : array_like
        Signal (465 nm) channel.
    tune : float, optional
        Bisquare tuning constant; smaller down-weights outliers more.
    max_iterations : int, optional
        MATLAB's limit is 50. Reaching it is normal here and not reported: 39 of
        41 recordings did, and MATLAB's results are those at 50 iterations.
        Running on changed the fit by at most 0.005 SD.

    Returns
    -------
    fit : numpy.ndarray
        The isosbestic signal scaled onto ``signal``.
    coefficients : numpy.ndarray
        ``[intercept, slope]``.
    """
    iso, signal = np.asarray(iso, dtype=float), np.asarray(signal, dtype=float)
    design = np.column_stack([np.ones_like(iso), iso])

    leverage = (np.linalg.qr(design)[0] ** 2).sum(axis=1)
    adjust = 1 / np.sqrt(1 - np.minimum(0.9999, leverage))
    smallest_spread = 1e-6 * np.std(signal, ddof=1) or 1.0
    tolerance = np.sqrt(np.finfo(float).eps)

    coefficients = np.linalg.lstsq(design, signal, rcond=None)[0]
    for _ in range(max_iterations):
        residual = (signal - design @ coefficients) * adjust
        # leave out the smallest (number of coefficients - 1) absolute residuals
        spread = np.median(np.sort(np.abs(residual))[design.shape[1] - 1:]) / 0.6745
        u = residual / (max(spread, smallest_spread) * tune)
        root_weight = np.where(np.abs(u) < 1, 1 - u ** 2, 0.0)  # square root of the bisquare weight
        previous = coefficients
        coefficients = np.linalg.lstsq(design * root_weight[:, None], signal * root_weight, rcond=None)[0]
        if np.all(np.abs(coefficients - previous)
                  <= tolerance * np.maximum(np.abs(coefficients), np.abs(previous))):
            break
    return design @ coefficients, coefficients


def standardize(x):
    """``(x - median) / std``, with the sample standard deviation."""
    return (x - np.median(x)) / np.std(x, ddof=1)


def _difference_penalty(n, order, lam):
    """Return ``lam * D'D`` in the upper banded form used by ``scipy.linalg.solveh_banded``.

    ``D`` is the ``order``-th difference matrix of size ``(n - order, n)``, so
    ``D'D`` is symmetric with ``order`` diagonals on each side of the main one.
    Row ``order`` of the output holds the main diagonal.
    """
    d = eye(n, format='csr')
    for _ in range(order):
        d = d[1:] - d[:-1]
    penalty = lam * (d.T @ d)

    banded = np.zeros((order + 1, n))
    for offset in range(order + 1):
        banded[order - offset, offset:] = penalty.diagonal(offset)
    return banded


def airpls(x, lam=1e8, order=1, wep=0.1, p=0.0, itermax=50):
    """Remove a slowly varying baseline with adaptive iteratively reweighted penalized least squares.

    This is a translation of ``airPLS.m`` (Zhimin Zhang, 2011;
    https://github.com/zmzhang/airPLS), the version the MATLAB photometry
    pipeline used. Each iteration fits a smooth curve ``z`` that minimizes
    ``sum(w * (x - z)**2) + lam * sum(diff(z, order)**2)``, then updates the
    weights from the residual ``d = x - z``:

    1. points above the baseline (``d >= 0``, treated as signal) get weight 0;
    2. the first and last ``wep`` fraction of the trace get weight ``p``;
    3. points below the baseline get ``exp(iteration * |d| / |sum(d[d < 0])|)``,
       which overrides rule 2.

    Iteration stops once the summed negative residual falls below 0.1 % of
    ``sum(|x|)``, or after ``itermax`` iterations. Reaching ``itermax`` is not
    treated as an error (it happens on real recordings).

    End weighting is off by default
    -------------------------------
    The MATLAB pipeline passed ``p=0.5``. Points above the baseline then keep
    weight 0.5 in the first and last 10 % of the trace instead of 0, so the
    baseline runs through the middle of the signal there but along the troughs
    everywhere else. In 38 recordings this left the troughs of the corrected
    465 nm trace about 1 SD lower at the ends than in the middle; with ``p=0``
    the difference was near zero. The lab therefore uses ``p=0``.

    dF/F computed with ``p=0`` is not comparable with dF/F from the MATLAB
    pipeline: do not mix the two in one analysis. Pass ``p=0.5`` to reproduce
    MATLAB results.

    Differences from ``airPLS.m``
    -----------------------------
    * The defaults are not those of ``airPLS.m``
      (``order=2, p=0.05, itermax=20``). ``lam``, ``order``, ``wep`` and
      ``itermax`` are the values the MATLAB pipeline passed (MATLAB's ``10e7``
      is ``1e8``); ``p`` is 0 as explained above.
    * One trace per call (``airPLS.m`` also accepts one trace per matrix row).
    * The linear system is solved with a banded solver instead of a sparse
      Cholesky factorization; it is the same system.

    Parameters
    ----------
    x : array_like
        1-D signal. Converted to double precision. Process each analysis time
        range separately, as the end weighting is relative to the array given.
    lam : float, optional
        Smoothness penalty; larger gives a stiffer baseline.
    order : int, optional
        Order of the difference penalty.
    wep : float, optional
        Fraction of samples at each end that rule 2 applies to. Has no effect
        when ``p=0``.
    p : float, optional
        Weight given to those end samples when they lie above the baseline.
        0 (default) treats them like all other samples.
    itermax : int, optional
        Maximum number of reweighting iterations.

    Returns
    -------
    corrected : numpy.ndarray
        ``x - baseline`` (``Xc`` in ``airPLS.m``).
    baseline : numpy.ndarray
        Fitted baseline (``Z`` in ``airPLS.m``).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f'x must be 1-D, got shape {x.shape}')
    n = x.size

    # MATLAB: wi = [1:ceil(n*wep) floor(n-n*wep):n]  (1-based, both ends inclusive)
    ends = np.r_[0:int(np.ceil(n * wep)), max(int(np.floor(n - n * wep)) - 1, 0):n]

    penalty = _difference_penalty(n, order, lam)
    system = penalty.copy()
    w = np.ones(n)
    for iteration in range(1, itermax + 1):
        system[order] = penalty[order] + w  # only the main diagonal depends on the weights
        baseline = solveh_banded(system, w * x)

        d = x - baseline
        below = d < 0
        negative_sum = abs(d[below].sum())
        if negative_sum < 0.001 * np.abs(x).sum():
            break

        w[~below] = 0
        w[ends] = p
        w[below] = np.exp(iteration * np.abs(d[below]) / negative_sum)

    return x - baseline, baseline
