"""Preprocessing driver: tank reading, behavior, dF/F, compile."""
import warnings
from pathlib import Path

from preprocessing import dff, tank_io, timestamps
from preprocessing.compile import compile_data

STEPS = ('read_tank', 'behavior', 'dff', 'compile')

DEFAULT_SETTINGS = {
    # Required; the folders and TANK_IDS, left empty, are asked for in dialogs
    'EXPERIMENT_TYPE': None,  # 'aversiveAM' or 'appetitiveAM'
    'TANK_ROOT': None,  # folder holding the tank folders
    'OUTPUT_DIR': None,  # project folder; one subfolder per tank, plus Data/
    'BEHAVIOR_DIR': None,  # ePsych files, one subfolder per subject (SUBJ-ID-####)
    'TANK_IDS': None,  # list of tank folder names; empty: chosen from a list of the tanks in TANK_ROOT

    # Optional
    'BLOCKS': None,  # block names to process; None = all; []: chosen from a list for each tank;
                     # or a dict {tank: [block, ...]}
    'BEHAVIOR_SOURCES': None,  # list of ePsych folders; None = found in BEHAVIOR_DIR/<subject>
    'CH465_NAME': '465A',
    'CH405_NAME': '405A',  # Rig 3 uses '415A'
    'USE_SAVED_TRANGES': True,  # reuse time ranges from an earlier run
    'SAVED_TRANGES_DIR': None,  # earlier MATLAB project folder, to reuse its config.mat ranges
    'SELECT_TRANGES': True,  # click ranges not found above; False = detect LED onset
    'DFF_METHOD': 'keevers2025_detrended_fit',  # preset of preprocessing.dff.DFF_PRESETS:
        # 'keevers2025_detrended_fit' (robust 405 fit on airPLS-detrended channels, dF/F against the 465 baseline),
        # 'ratio' (no fit: dF/F of the 465/405 ratio against its own airPLS baseline),
        # 'caraslab' (MATLAB pipeline, detrended dF in SD units), 'keevers2025' (published method) or
        # 'guppy' (GuPPy defaults); or a dict of preprocessing.dff.compute_dff options overriding the
        # default preset, e.g. {'normalize': 'null_z'} or {'preset': 'caraslab'}
    'AIRPLS': None,  # overrides of preprocessing.dff.AIRPLS_DEFAULTS (presets that use airPLS)
    'SUBTRACT_405': True,
    'PLOT': True,
    'STEPS': {step: True for step in STEPS},
}


def _check_paths(s):
    """Raise before any work if a folder the run needs is missing (not after hours of processing)."""
    missing = []
    for tank_id in s['TANK_IDS']:
        if s['STEPS']['read_tank'] and not (Path(s['TANK_ROOT']) / tank_id).is_dir():
            missing.append(f'tank {Path(s["TANK_ROOT"]) / tank_id}')
        if s['STEPS']['behavior'] and not s['BEHAVIOR_SOURCES']:
            folder = Path(s['BEHAVIOR_DIR']) / tank_io.subject_from_tank(tank_id)
            if not folder.is_dir():
                missing.append(f'behavior folder {folder}')
    for folder in s['BEHAVIOR_SOURCES'] or []:
        if s['STEPS']['behavior'] and not Path(folder).is_dir():
            missing.append(f'behavior folder {folder}')
    if s['SAVED_TRANGES_DIR'] and not Path(s['SAVED_TRANGES_DIR']).is_dir():
        missing.append(f'SAVED_TRANGES_DIR {s["SAVED_TRANGES_DIR"]}')
    if missing:
        raise FileNotFoundError('Not found:\n  ' + '\n  '.join(missing))


def _ask_missing(s, settings):
    """Ask in dialogs for the folders and tanks left empty; the answers also go into ``settings``."""
    asked = {}

    def answer(key, value):
        if not value:
            raise ValueError(f'Setting {key} is required (nothing was chosen in the dialog)')
        s[key] = asked[key] = value

    needs_behavior_dir = s['STEPS']['behavior'] and not (s['BEHAVIOR_DIR'] or s['BEHAVIOR_SOURCES'])
    if s['TANK_ROOT'] and s['OUTPUT_DIR'] and s['TANK_IDS'] and s['BLOCKS'] != [] and not needs_behavior_dir:
        return
    from preprocessing import dialogs  # tkinter, only when a dialog is needed

    if not s['TANK_ROOT']:
        answer('TANK_ROOT', dialogs.choose_folder('Folder holding the tank folders (TANK_ROOT)'))
    if not s['OUTPUT_DIR']:
        answer('OUTPUT_DIR', dialogs.choose_folder('Project folder for the output (OUTPUT_DIR)'))
    if not s['TANK_IDS']:
        if not Path(s['TANK_ROOT']).is_dir():
            raise FileNotFoundError(f'Not found:\n  TANK_ROOT {s["TANK_ROOT"]}')
        answer('TANK_IDS', dialogs.choose_tanks(s['TANK_ROOT'], s['OUTPUT_DIR']))
    if s['BLOCKS'] == []:
        answer('BLOCKS', {tank_id: dialogs.choose_blocks(Path(s['TANK_ROOT']) / tank_id, s['OUTPUT_DIR'])
                          for tank_id in s['TANK_IDS']})
        for tank_id, blocks in s['BLOCKS'].items():
            if not blocks:
                raise ValueError(f'Setting BLOCKS: no block was chosen for {tank_id}')
    if needs_behavior_dir:
        answer('BEHAVIOR_DIR', dialogs.choose_folder('ePsych files, one subfolder per subject (BEHAVIOR_DIR)',
                                                     s['OUTPUT_DIR']))
    settings.update(asked)
    print('Chosen in dialogs (put these in the settings to skip the dialogs next time):')
    for key, value in asked.items():
        print(f"    '{key}': " + (f"r'{value}'," if isinstance(value, str) else f'{value!r},'))


def run_preprocessing(settings):
    """Preprocess every tank in ``settings['TANK_IDS']``.

    Parameters
    ----------
    settings : dict
        See :data:`DEFAULT_SETTINGS`; keys left out take the default.
        ``TANK_ROOT``, ``OUTPUT_DIR``, ``BEHAVIOR_DIR`` (when the behavior
        step needs it) and ``TANK_IDS`` left empty are asked for in dialogs,
        and the answers are written into ``settings``, so that the caller
        (the notebook's analysis settings) sees them.

    Returns
    -------
    dict
        For each tank, the blocks whose dF/F failed, with the error message.
    """
    unknown = set(settings) - set(DEFAULT_SETTINGS)
    if unknown:
        raise KeyError(f'Unknown settings: {sorted(unknown)}')
    s = {**DEFAULT_SETTINGS, **settings}
    s['STEPS'] = {**DEFAULT_SETTINGS['STEPS'], **s['STEPS']}
    if set(s['STEPS']) - set(STEPS):
        raise KeyError(f'Unknown steps: {sorted(set(s["STEPS"]) - set(STEPS))}')
    if not s['EXPERIMENT_TYPE']:
        raise ValueError('Setting EXPERIMENT_TYPE is required')
    if s['EXPERIMENT_TYPE'] not in timestamps.EXPERIMENT_TYPES:
        raise ValueError(f'EXPERIMENT_TYPE must be one of {timestamps.EXPERIMENT_TYPES}, not {s["EXPERIMENT_TYPE"]!r}')
    if isinstance(s['TANK_IDS'], str):
        raise TypeError("TANK_IDS must be a list, e.g. ['SUBJ-ID-1234-260101-120000']")
    dff.resolve_dff_settings(s['DFF_METHOD'])  # a misspelt method fails here, not after reading the tanks
    _ask_missing(s, settings)
    _check_paths(s)

    failures, flagged = {}, {}
    for tank_id in s['TANK_IDS']:
        print(f'\n===== {tank_id} =====')
        save_dir = Path(s['OUTPUT_DIR']) / tank_id
        tank_blocks = s['BLOCKS'].get(tank_id) if isinstance(s['BLOCKS'], dict) else s['BLOCKS']

        if s['STEPS']['read_tank']:
            tank_io.reformat_tank(Path(s['TANK_ROOT']) / tank_id, save_dir, tank_blocks,
                                  s['CH465_NAME'], s['CH405_NAME'], s['EXPERIMENT_TYPE'])
        if not save_dir.is_dir():
            warnings.warn(f'{save_dir} does not exist; run the read_tank step first. Skipping tank.')
            continue
        blocks = tank_blocks or [name for name in tank_io.list_blocks(save_dir) if name != 'Behavior']

        if s['STEPS']['behavior']:
            sources = s['BEHAVIOR_SOURCES'] or timestamps.find_source_folders(
                Path(s['BEHAVIOR_DIR']) / tank_io.subject_from_tank(tank_id))
            timestamps.process_behavior(s['EXPERIMENT_TYPE'], sources, save_dir)

        if s['STEPS']['dff']:
            for block in blocks:
                print(f'dF/F of {block}...')
                saved = Path(s['SAVED_TRANGES_DIR']) / tank_id / block if s['SAVED_TRANGES_DIR'] else None
                try:
                    dff.process_block(save_dir / block, use_saved_tranges=s['USE_SAVED_TRANGES'],
                                      saved_tranges_dir=saved, select_manually=s['SELECT_TRANGES'],
                                      airpls_settings=s['AIRPLS'], subtract_405=s['SUBTRACT_405'],
                                      make_plot=s['PLOT'], dff_settings=s['DFF_METHOD'])
                    block_info = dff.load_info(save_dir / block, events=False) or {}
                    if block_info.get('dff', {}).get('flags'):
                        flagged.setdefault(tank_id, []).append(block)
                except Exception as error:  # one bad block must not stop the others
                    warnings.warn(f'dF/F failed for {block}: {type(error).__name__}: {error}')
                    failures.setdefault(tank_id, {})[block] = f'{type(error).__name__}: {error}'

        if s['STEPS']['compile']:
            compile_data(save_dir, blocks=blocks)

    if flagged:
        print('\nNegative 405 fit slope, 405 LED possibly too high (flags saved in each block info file):')
        for tank_id, names in flagged.items():
            print(f'    {tank_id}: {", ".join(names)}')
    if failures:
        print(f'\ndF/F failed for: {failures}')
    return failures
