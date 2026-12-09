"""Match ePsych sessions to recordings and write event timestamps and trial tables.

Replaces the ``aversiveAM_synapse`` and ``appetitiveAM_synapse`` cases of
``caraslab_outputBehaviorTimestamps.m`` and the folder loop of
``caraslab_behav_pipeline.m``.
"""
import warnings
from pathlib import Path

from preprocessing import epsych_io
from preprocessing.tank_io import PARADIGMS, list_blocks, load_info, save_info
from preprocessing.timestamps.aversive import process_aversive
from preprocessing.timestamps.appetitive import process_appetitive

EXPERIMENT_TYPES = ('aversiveAM', 'appetitiveAM')

# Entries of the metadata ``files`` written by this step; cleared before it runs again on a recording
BEHAVIOR_FILES = ('trial_info', 'spout_timestamps', 'opto_timestamps', 'camera_timestamps', 'platform_timestamps',
                  'trough_timestamps', 'pellet_timestamps', 'sound_timestamps')


def find_source_folders(behavior_dir):
    """The folders of one subject that hold ePsych files.

    These are the subfolders with ``.mat`` files (for example
    ``4A_adaptiveDelay``), or ``behavior_dir`` itself if none has any.
    """
    behavior_dir = Path(behavior_dir)
    if not behavior_dir.is_dir():
        raise FileNotFoundError(f'Behavior folder does not exist: {behavior_dir}')
    sources = [behavior_dir / name for name in list_blocks(behavior_dir)
               if name != 'Behavior' and epsych_io.session_files(behavior_dir / name)]
    if sources:
        loose = epsych_io.session_files(behavior_dir)
        if loose:
            print(f'Note: {len(loose)} .mat file(s) directly in {behavior_dir} are not used, '
                  f'because it has subfolders with sessions')
        return sources
    return [behavior_dir] if epsych_io.session_files(behavior_dir) else []


def process_behavior(experiment_type, source_folders, save_dir):
    """Run the behavior step for one tank.

    The metadata of every recording gets the paradigm, the ePsych session
    matched (``behavior``) and the files written for it (``files``), or
    ``behavior: None`` if it got none.

    Parameters
    ----------
    experiment_type : {'aversiveAM', 'appetitiveAM'}
    source_folders : sequence of str or pathlib.Path
        Folders of ePsych files, see :func:`find_source_folders`. Output of
        each goes to ``<save_dir>/Behavior/<folder name>/``.
    save_dir : str or pathlib.Path
        Output folder of the tank (the one the tank step wrote to).
    """
    if experiment_type not in EXPERIMENT_TYPES:
        raise ValueError(f'experiment_type must be one of {EXPERIMENT_TYPES}, not {experiment_type!r}')
    save_dir = Path(save_dir)

    sources = []  # (output folder, sessions)
    for folder in map(Path, source_folders):
        print(f'Loading ePsych sessions in {folder}...')
        sessions = epsych_io.load_source_folder(folder)
        if not sessions:
            continue
        out_dir = save_dir / 'Behavior' / folder.name
        out_dir.mkdir(parents=True, exist_ok=True)
        if experiment_type == 'appetitiveAM':
            for session in sessions:
                epsych_io.add_outcomes(session)
            epsych_io.write_appetitive_behavior(sessions, out_dir)
        sources.append((out_dir, sessions))

    blocks = [save_dir / name for name in list_blocks(save_dir) if name != 'Behavior'] if save_dir.is_dir() else []
    blocks = [(block_dir, info) for block_dir in blocks if (info := load_info(block_dir)) is not None]
    process = process_aversive if experiment_type == 'aversiveAM' else process_appetitive
    for block_dir, info in blocks:
        info['paradigm'] = PARADIGMS[experiment_type]
        for key in BEHAVIOR_FILES:  # a recording no longer matched must not keep files of an earlier run
            info['files'].pop(key, None)
        info['behavior'] = None
        try:
            result = process(block_dir, info, sources)
        except Exception as error:  # one bad recording must not stop the others
            warnings.warn(f'{block_dir.name}: behavior step failed ({type(error).__name__}: {error}); '
                          f'no timestamps or trial table for it (dF/F is still computed)')
            result = None
        if result is not None:
            files, info['behavior'] = result
            info['files'].update(files)
        save_info(block_dir, info)  # with the events, which the appetitive step can add to
