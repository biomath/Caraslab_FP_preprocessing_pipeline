"""Read TDT Synapse tank blocks and save raw signals and recording metadata.

Replaces ``caraslab_reformat_synapse_FP_data.m``. For every block it writes,
in ``<save_dir>/<block>/``:

* ``<block>_rawRecording.csv`` -- columns ``Time, Ch465_mV, Ch405_mV``;
* ``<block>_metadata.json`` -- what the recording is and which files belong
  to it (see :data:`METADATA_FIELDS`); later steps add to it;
* ``<block>_epocs.json`` -- the event (epoc) timestamps of every TTL line.

The two JSON files take the place of MATLAB's ``<block>.info`` file. The
MATLAB step also saved the whole tank struct to ``<block>.mat``; nothing reads
it, so it is not written.
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import tdt

METADATA_VERSION = 1

METADATA_FIELDS = {
    'metadata_version': 'version of this layout',
    'subject': 'subject ID (first three parts of the tank folder name)',
    'block': 'Synapse block name',
    'tank': 'tank folder name',
    'paradigm': "'AversiveAM' or 'AppetitiveAM'",
    'session_type': "'Active', 'PassivePre', 'PassivePost', 'Passive', 'Extinction', 'SpoutTraining' or "
                    "'Unknown' (read from the block name; edit it here if the block was misnamed)",
    'date': 'recording date, YYMMDD',
    'start_time': 'recording start, ISO format',
    'duration': 'recording length (s)',
    'fs': 'sampling rate (Hz)',
    'streams': 'tank stream of each signal column',
    'ttl_lines': 'number of events of each TTL line (the events are in <block>_epocs.json)',
    'files': 'files of the recording, relative to the folder of this file',
    'behavior': 'ePsych session matched to the recording (None if none)',
    'dff': 'time ranges and settings of the dF/F (None until computed)',
    'source': 'tank block read',
}

PARADIGMS = {'aversiveAM': 'AversiveAM', 'appetitiveAM': 'AppetitiveAM'}

# Session type from the block name (letters and digits only, lower case); first match wins
SESSION_TYPES = (('passivepre', 'PassivePre'), ('passivepost', 'PassivePost'), ('passive', 'Passive'),
                 ('extinction', 'Extinction'), ('spoutam', 'SpoutTraining'),
                 ('aversive', 'Active'), ('appetitive', 'Active'), ('1ifc', 'Active'))


def subject_from_tank(tank_name):
    """First three dash-separated parts of a tank folder name (``SUBJ-ID-1268``)."""
    return '-'.join(tank_name.split('-')[:3])


def session_type_from_block(block):
    """Session type of a block, from its name (``FP-PassivePre-260604-101508`` -> ``PassivePre``)."""
    tag = re.sub(r'[^a-z0-9]', '', block.lower())
    return next((label for key, label in SESSION_TYPES if key in tag), 'Unknown')


def stream_key(name):
    """Return the name ``tdt`` gives a stream (``x465A`` or ``465A`` -> ``_465A``)."""
    bare = name[1:] if name[:1] in ('x', '_') and name[1:2].isdigit() else name
    return '_' + bare if bare[:1].isdigit() else bare


def list_blocks(directory):
    """Return the names of the non-hidden folders in ``directory``, sorted."""
    return sorted(p.name for p in Path(directory).iterdir() if p.is_dir() and not p.name.startswith('.'))


def read_block(block_path, ch465='465A', ch405='405A', experiment_type=None):
    """Read one tank block.

    Parameters
    ----------
    block_path : str or pathlib.Path
        Block folder inside a tank.
    ch465, ch405 : str, optional
        Stream names of the signal and isosbestic channels (Rig 3 uses
        ``415A`` for the isosbestic one).
    experiment_type : {'aversiveAM', 'appetitiveAM'}, optional
        Recorded as the ``paradigm`` of the metadata.

    Returns
    -------
    info : dict
        Recording metadata (:data:`METADATA_FIELDS`) and ``epocs``: for each
        epoc, lists ``onset``, ``offset`` (``inf`` if the recording ended
        first) and ``data``.
    raw : pandas.DataFrame
        Columns ``Time`` (s), ``Ch465_mV``, ``Ch405_mV``.
    """
    block = tdt.read_block(str(block_path), evtype=['epocs', 'streams'])
    if block is None:
        raise IOError(f'tdt could not read {block_path}')

    name = Path(block_path).name
    streams = {}
    for column, store in (('Ch465_mV', ch465), ('Ch405_mV', ch405)):
        key = stream_key(store)
        if key not in block.streams.keys():
            raise KeyError(f'Stream {key} not found. Streams in this block: {list(block.streams.keys())}')
        streams[column] = block.streams[key]
    main, iso = streams['Ch465_mV'], streams['Ch405_mV']
    fs = float(main.fs)
    n = min(len(main.data), len(iso.data))
    if len(main.data) != len(iso.data):  # an interrupted recording can end one channel early
        warnings.warn(f'{name}: the channels differ in length ({len(main.data)} and {len(iso.data)} samples); '
                      f'both cut to {n}')

    raw = pd.DataFrame({'Time': np.linspace(0, n / fs, n),
                        'Ch465_mV': main.data[:n],
                        'Ch405_mV': iso.data[:n]})

    epocs = {}
    for epoc_name in block.epocs.keys():
        epoc = block.epocs[epoc_name]
        epocs[epoc_name] = {key: np.asarray(epoc[key], dtype=float).ravel().tolist()
                            for key in ('onset', 'offset', 'data')}
    if not epocs:
        warnings.warn(f'{name}: no TTL lines (epocs) were recorded. dF/F is still computed, '
                      f'but there are no events to align it to, and the behavior step skips it')

    # tdt gives no duration when the block did not end cleanly (recording interrupted)
    duration = getattr(block.info, 'duration', None)
    if duration is None:
        warnings.warn(f'{name}: the block did not end cleanly (interrupted recording?); '
                      f'its length is taken from the signal')

    block_name = block.info.blockname
    session_type = session_type_from_block(block_name)
    if session_type == 'Unknown':
        warnings.warn(f'{name}: session type not recognized in the block name; set session_type in its '
                      f'metadata file (one of {sorted({label for _, label in SESSION_TYPES})}), or the '
                      f'analysis skips it')
    start = block.info.start_date
    info = {'metadata_version': METADATA_VERSION,
            'subject': subject_from_tank(Path(block_path).parent.name),
            'block': block_name,
            'tank': Path(block_path).parent.name,
            'paradigm': PARADIGMS.get(experiment_type),
            'session_type': session_type,
            'date': start.strftime('%y%m%d'),
            'start_time': start.isoformat(),
            'duration': duration.total_seconds() if duration is not None else n / fs,
            'fs': fs,
            'streams': {column: stream_key(store) for column, store in (('Ch465_mV', ch465), ('Ch405_mV', ch405))},
            'ttl_lines': {epoc_name: len(epoc['onset']) for epoc_name, epoc in epocs.items()},
            'files': {'raw_recording': f'{name}_rawRecording.csv', 'epocs': f'{name}_epocs.json'},
            'behavior': None,
            'dff': None,
            'source': str(Path(block_path).resolve()),
            'epocs': epocs}
    return info, raw


def info_path(block_dir):
    """Path of the metadata file of a processed block folder."""
    block_dir = Path(block_dir)
    return block_dir / f'{block_dir.name}_metadata.json'


def epocs_path(block_dir):
    """Path of the event file of a processed block folder."""
    block_dir = Path(block_dir)
    return block_dir / f'{block_dir.name}_epocs.json'


def load_info(block_dir, events=True):
    """Load the metadata of a block folder, or return None if it has none.

    With ``events``, the TTL events are loaded too, as ``info['epocs']``.
    """
    path = info_path(block_dir)
    if not path.is_file():
        return None
    with open(path, encoding='utf-8') as f:
        info = json.load(f)
    if events:
        with open(epocs_path(block_dir), encoding='utf-8') as f:
            info['epocs'] = json.load(f)
    return info


def save_info(block_dir, info):
    """Write the metadata of a block folder, and its TTL events if ``info`` has them."""
    metadata = {key: value for key, value in info.items() if key != 'epocs'}
    with open(info_path(block_dir), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    if 'epocs' in info:
        with open(epocs_path(block_dir), 'w', encoding='utf-8') as f:
            json.dump(info['epocs'], f)


def reformat_tank(tank_dir, save_dir, blocks=None, ch465='465A', ch405='405A', experiment_type=None):
    """Convert the blocks of one tank to raw signal and metadata files.

    Parameters
    ----------
    tank_dir : str or pathlib.Path
        Tank folder holding one folder per block.
    save_dir : str or pathlib.Path
        Output folder for this tank; one subfolder per block is made.
    blocks : sequence of str, optional
        Block names to convert. Default: all blocks in ``tank_dir``.
    ch465, ch405, experiment_type : str, optional
        See :func:`read_block`.

    Returns
    -------
    list of str
        Blocks that were converted. Blocks that cannot be read are skipped
        with a warning.
    """
    tank_dir, save_dir = Path(tank_dir), Path(save_dir)
    if not tank_dir.is_dir():
        raise FileNotFoundError(f'Tank directory does not exist: {tank_dir}')

    done = []
    for name in (list_blocks(tank_dir) if blocks is None else blocks):
        print(f'Reading tank block {name}...')
        try:
            info, raw = read_block(tank_dir / name, ch465, ch405, experiment_type)
        except Exception as error:  # one bad block must not stop the others
            warnings.warn(f'Skipping block {name}: {type(error).__name__}: {error}')
            continue
        block_dir = save_dir / name
        block_dir.mkdir(parents=True, exist_ok=True)
        raw.to_csv(block_dir / f'{name}_rawRecording.csv', index=False, lineterminator='\r\n')
        save_info(block_dir, info)
        done.append(name)
    return done
