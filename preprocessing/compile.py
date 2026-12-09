"""Collect one tank's outputs into the project ``Data`` folder (``compile_FPdata_for_analyses.m``)."""
import json
import shutil
from pathlib import Path, PurePosixPath

from preprocessing.tank_io import list_blocks, load_info

METADATA_SUFFIX = '_metadata.json'


def compiled_metadata(info, block_dir):
    """The metadata of a recording as written to ``Data/Key files``.

    Paths in ``files`` become relative to ``Key files``. Files that are not
    copied to ``Data`` (raw recording, events, plot) are left out; the added
    ``block_folder`` is where they are.
    """
    files = {}
    for key, path in info['files'].items():
        path = PurePosixPath(path)
        if path.parent == PurePosixPath('Info files'):
            files[key] = path.name
        elif key == 'dff':
            files[key] = f'../Whole session signal/{path.name}'
    return {**info, 'files': files, 'block_folder': str(Path(block_dir).resolve())}


def compile_data(save_dir, data_dir=None, blocks=None):
    """Copy event files, dF/F traces, behavior files and metadata of one tank.

    The metadata of each recording goes to
    ``Key files/<subject>_<block>_metadata.json``; the analysis finds the
    recordings and their files from these.

    Parameters
    ----------
    save_dir : str or pathlib.Path
        Output folder of the tank.
    data_dir : str or pathlib.Path, optional
        Default: ``Data`` next to the tank folder.
    blocks : sequence of str, optional
        Recordings to copy. Default: all. Behavior files are always copied.
    """
    save_dir = Path(save_dir)
    data_dir = Path(data_dir) if data_dir else save_dir.parent / 'Data'
    key_files = data_dir / 'Key files'
    traces = data_dir / 'Whole session signal'
    behavior = data_dir / 'Behavioral performance'
    for folder in (key_files, traces, behavior):
        folder.mkdir(parents=True, exist_ok=True)

    if blocks is None:
        blocks = [name for name in list_blocks(save_dir) if name != 'Behavior']
    n_events = n_traces = n_metadata = 0
    for name in blocks:
        for path in (save_dir / name / 'Info files').glob('*.csv'):
            shutil.copy2(path, key_files / path.name)
            n_events += 1
        for path in (save_dir / name).glob('*_dff.csv'):
            shutil.copy2(path, traces / path.name)
            n_traces += 1
        info = load_info(save_dir / name, events=False)
        if info is not None:
            with open(key_files / f'{info["subject"]}_{name}{METADATA_SUFFIX}', 'w', encoding='utf-8') as f:
                json.dump(compiled_metadata(info, save_dir / name), f, indent=2)
            n_metadata += 1

    if (save_dir / 'Behavior').is_dir():
        for name in list_blocks(save_dir / 'Behavior'):
            shutil.copytree(save_dir / 'Behavior' / name, behavior / name, dirs_exist_ok=True)
    print(f'Copied {n_events} event/trial files, {n_traces} dF/F traces and {n_metadata} metadata files to {data_dir}')
