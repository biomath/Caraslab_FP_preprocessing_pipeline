"""Dialogs asking for the folders and tanks of a preprocessing run.

The windows are kept above all others: a notebook kernel runs in the
background, so Windows would otherwise open them behind the notebook.
"""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog


def _front(window):
    window.attributes('-topmost', True)
    window.lift()
    window.focus_force()


def choose_folder(title, initial_dir=None):
    """Ask for a folder; return its path, or None if the dialog was cancelled."""
    root = tk.Tk()
    root.withdraw()
    _front(root)
    try:
        folder = filedialog.askdirectory(parent=root, title=title, initialdir=initial_dir or None)
    finally:
        root.destroy()
    return str(Path(folder)) if folder else None


def choose_tanks(tank_root, output_dir=None):
    """Ask which tank folders of ``tank_root`` to process.

    Parameters
    ----------
    tank_root : str or pathlib.Path
        Folder holding the tank folders.
    output_dir : str or pathlib.Path, optional
        Output folder of the run; tanks it already has a folder for are marked.

    Returns
    -------
    list of str
        Names of the chosen tank folders, in listed order; empty if the
        dialog was cancelled or nothing was chosen.
    """
    return _choose_subfolders(tank_root, 'Tanks to preprocess (TANK_IDS)', f'Tanks in {tank_root}', output_dir)


def choose_blocks(tank_dir, output_dir=None):
    """Ask which recording blocks of one tank to process.

    Parameters
    ----------
    tank_dir : str or pathlib.Path
        Tank folder.
    output_dir : str or pathlib.Path, optional
        Output folder of the run; blocks it already has a folder for (in
        ``output_dir/<tank>``) are marked.

    Returns
    -------
    list of str
        Names of the chosen block folders, in listed order; empty if the
        dialog was cancelled or nothing was chosen.
    """
    tank = Path(tank_dir).name
    return _choose_subfolders(tank_dir, f'Blocks of {tank} (BLOCKS)', f'Blocks of tank {tank}',
                              Path(output_dir) / tank if output_dir else None)


def choose_subjects(behavior_dir):
    """Ask which subject folders of ``behavior_dir`` to process; return their names (empty if cancelled)."""
    return _choose_subfolders(behavior_dir, 'Subjects (SUBJECTS)', f'Subjects in {behavior_dir}')


def _choose_subfolders(folder, title, heading, output_dir=None):
    """List the subfolders of ``folder``; return the names chosen (empty if cancelled)."""
    names = sorted(p.name for p in Path(folder).iterdir() if p.is_dir() and not p.name.startswith('.'))
    if not names:
        return []
    done = {name for name in names if output_dir and (Path(output_dir) / name).is_dir()}
    labels = [f'{name}   (in output folder)' if name in done else name for name in names]
    chosen = []

    root = tk.Tk()
    root.title(title)
    tk.Label(root, justify='left', text=f'{heading}\n'
             'Click to choose one; Ctrl+click or Shift+click to choose several.').pack(anchor='w', padx=10, pady=(10, 4))
    frame = tk.Frame(root)
    frame.pack(fill='both', expand=True, padx=10)
    listbox = tk.Listbox(frame, selectmode='extended', exportselection=False, activestyle='none',
                         width=max(50, max(map(len, labels)) + 2), height=min(25, len(labels)))
    scrollbar = tk.Scrollbar(frame, command=listbox.yview)
    listbox.config(yscrollcommand=scrollbar.set)
    listbox.pack(side='left', fill='both', expand=True)
    scrollbar.pack(side='right', fill='y')
    listbox.insert('end', *labels)

    def accept(_=None):
        chosen.extend(names[i] for i in listbox.curselection())
        root.destroy()

    buttons = tk.Frame(root)
    buttons.pack(pady=10)
    for label, command in (('Select all', lambda: listbox.selection_set(0, 'end')), ('OK', accept),
                           ('Cancel', root.destroy)):
        tk.Button(buttons, text=label, width=10, command=command).pack(side='left', padx=5)
    listbox.bind('<Double-Button-1>', accept)
    root.bind('<Return>', accept)
    root.bind('<Escape>', lambda _: root.destroy())

    def take_focus():  # minimizing and restoring lets a background process (the kernel) take the keyboard
        root.iconify()
        root.deiconify()
        root.focus_force()
        listbox.focus_set()

    _front(root)
    root.after(200, take_focus)
    root.mainloop()
    return chosen
