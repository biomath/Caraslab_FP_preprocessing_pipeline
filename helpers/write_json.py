"""Helper for serializing pipeline data structures (including numpy values) to a JSON file."""
from os import sep, makedirs, replace, getpid
from helpers.NumpyEncoder import NumpyEncoder
import json


def write_json(cur_data, output_path, json_filename):
    """Write a data structure to disk as a pretty-printed JSON file.

    Creates ``output_path`` if it does not already exist. Numpy scalars and
    arrays anywhere in ``cur_data`` are serialized via :class:`~helpers.NumpyEncoder.NumpyEncoder`.

    Parameters
    ----------
    cur_data : dict or list
        JSON-serializable data structure to write; may contain numpy
        integers, floats, or arrays.
    output_path : str
        Directory to write the file into. Created (including parents) if missing.
    json_filename : str
        Filename (including ``.json`` extension) to write within ``output_path``.

    Returns
    -------
    None
    """
    makedirs(output_path, exist_ok=True)
    final_path = output_path + sep + json_filename
    # Serialize first so a serialization error can't leave a truncated file behind
    serialized = json.dumps(cur_data, cls=NumpyEncoder, indent=4)
    # Write to a temp file, then atomically swap it in; an interrupted write
    # leaves the previous JSON intact instead of an empty/partial file
    tmp_path = final_path + '.' + str(getpid()) + '.tmp'
    with open(tmp_path, 'w') as cur_json:
        cur_json.write(serialized)
    replace(tmp_path, final_path)