"""Check that unusual recordings are processed with a warning instead of stopping the run.

Cases, each on a copy of one real tank block (the tank is not changed):

1. interrupted recording: the block has no end marker (Synapse stopped abnormally);
2. the 465 and 405 channels differ in length;
3. no TTL lines (epocs) at all: the behavior step of both experiment types,
   dF/F and the diagnostic plot.

Usage (from the repository root; any short block will do)::

    .venv\\Scripts\\python -m tests.check_edge_cases --block "<tank>\\<block>"
"""
import argparse
import shutil
import tempfile
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
import tdt

from preprocessing import dff, epsych_io, tank_io
from preprocessing.timestamps import process_aversive, process_appetitive

TSQ_RECORD = 40  # bytes; the last record of a cleanly ended block is the end marker


def _copy_block(block, destination):
    """Copy a block into ``destination/<tank>/<block>`` (camera videos left out)."""
    target = destination / block.parent.name / block.name
    shutil.copytree(block, target, ignore=shutil.ignore_patterns('*.avi', '*.mp4'))
    return target


def _read(tank, save_dir, name, change=None):
    """Run the tank step, optionally changing what tdt returns; return (info, raw, warning texts)."""
    original = tdt.read_block

    def patched(*args, **kwargs):
        block = original(*args, **kwargs)
        if change:
            change(block)
        return block

    tank_io.tdt.read_block = patched
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            done = tank_io.reformat_tank(tank, save_dir, [name])
    finally:
        tank_io.tdt.read_block = original
    texts = [str(w.message) for w in caught if not issubclass(w.category, ResourceWarning)]
    if not done:
        return None, None, texts
    return tank_io.load_info(save_dir / name), pd.read_csv(save_dir / name / f'{name}_rawRecording.csv'), texts


def check(block):
    block = Path(block)
    results = []

    def report(case, ok, detail):
        results.append(ok)
        print(f'{"ok  " if ok else "FAIL"} {case}: {detail}')

    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)

        # 1. interrupted recording
        copy = _copy_block(block, temporary / 'interrupted')
        tsq = next(copy.glob('*.tsq'))
        tsq.write_bytes(tsq.read_bytes()[:-TSQ_RECORD])
        info, raw, texts = _read(copy.parent, temporary / 'out1' / copy.parent.name, copy.name)
        report('interrupted recording', info is not None and any('did not end cleanly' in t for t in texts),
               f'{len(raw) if raw is not None else 0} samples; warnings: {texts}')

        # 2. channels of different length
        def shorten(b):
            key = next(k for k in b.streams.keys() if k.startswith('_405') or k.startswith('_415'))
            b.streams[key].data = b.streams[key].data[:-5]
        info, raw, texts = _read(block.parent, temporary / 'out2' / block.parent.name, block.name, shorten)
        report('channels differ in length', info is not None and any('differ in length' in t for t in texts),
               f'{len(raw) if raw is not None else 0} samples; warnings: {texts}')

        # 3. no TTL lines
        def no_epocs(b):
            b.epocs = tdt.StructType()
        save_dir = temporary / 'out3' / block.parent.name
        info, raw, texts = _read(block.parent, save_dir, block.name, no_epocs)
        report('no TTL lines: tank step', info is not None and info['epocs'] == {}
               and any('no TTL lines' in t for t in texts), f'warnings: {texts}')

        block_dir = save_dir / block.name
        session = epsych_io.Session(file=Path('test.mat'), name='SUBJ-ID-0', date='01-Jan-2026',
                                    start=datetime.fromisoformat(info['start_time']), block=block.name,
                                    bits=dict(epsych_io.DEFAULT_BITS), trials=[{'RespCode': 1.0}] * 3)
        for name, process in (('aversive', process_aversive), ('appetitive', process_appetitive)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    process(block_dir, info, [(temporary / 'behavior', [session])])
                    error = None
                except Exception as e:  # noqa: BLE001
                    error = f'{type(e).__name__}: {e}'
            texts = [str(w.message) for w in caught]
            report(f'no TTL lines: {name} behavior step', error is None and any('not recorded' in t for t in texts),
                   error or f'warnings: {texts}')

        start, end = float(raw.Time.iloc[0]), float(raw.Time.iloc[-1])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                written = dff.process_block(block_dir, tranges=[[start + (end - start) * 0.2, end]])
                error = None
            except Exception as e:  # noqa: BLE001
                written, error = None, f'{type(e).__name__}: {e}'
        texts = [str(w.message) for w in caught]
        plot = list(block_dir.glob('*_trialPlot.pdf'))
        report('no TTL lines: dF/F and plot', error is None and written is not None and written.is_file() and plot
               and any('no TTL events' in t for t in texts), error or f'warnings: {texts}')

    print(f'\n{sum(results)} of {len(results)} checks passed')
    return int(not all(results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--block', required=True, help='a tank block folder (short ones are faster)')
    raise SystemExit(check(parser.parse_args().block))
