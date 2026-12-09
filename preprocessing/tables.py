"""CSV writers that format values the way the MATLAB pipeline did."""
import numpy as np


def write_table(path, table):
    """Write a DataFrame like MATLAB's ``writetable``.

    Floats get up to 15 significant digits (so whole numbers have no decimal
    point), missing values are ``NaN`` and lines end in CRLF.

    Parameters
    ----------
    path : str or pathlib.Path
        File to write.
    table : pandas.DataFrame
        Boolean columns are written as 0 and 1.
    """
    out = table.copy()
    for column in out.columns[out.dtypes == bool]:
        out[column] = out[column].astype(int)
    out.to_csv(path, index=False, float_format='%.15g', na_rep='NaN', lineterminator='\r\n')


def _fixed(value):
    """Format a number like MATLAB's ``%f``."""
    if np.isnan(value):
        return 'NaN'
    if np.isinf(value):
        return 'Inf' if value > 0 else '-Inf'
    return f'{value:.6f}'


def write_epoc_csv(path, subj_id, session_id, value_names, *values):
    """Write a timestamp file with six decimals, one row per event.

    Parameters
    ----------
    path : str or pathlib.Path
        File to write.
    subj_id, session_id : str
        Repeated in the ``Subj_id`` and ``behav_sessions_id`` columns.
    value_names : sequence of str
        Header names of the value columns.
    *values : array_like
        One equally long 1-D array per name in ``value_names``.
    """
    with open(path, 'w', newline='\n', encoding='utf-8') as f:
        f.write(','.join(['Subj_id', 'behav_sessions_id', *value_names]) + '\n')
        for row in zip(*values):
            f.write(','.join([subj_id, session_id, *(_fixed(v) for v in row)]) + '\n')
