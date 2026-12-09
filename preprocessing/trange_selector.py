"""Pick the time ranges to analyze by clicking on the raw recording."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button


def select_tranges(time, iso, main, title='', backend='TkAgg'):
    """Show the recording and return the time ranges the user selects.

    Click once for the start and once for the end of a range; repeat for more
    ranges. ``Undo`` removes the last range, ``Clear`` removes all and ``Run``
    accepts. Zooming or panning with the toolbar does not add clicks. A range
    that overlaps another or holds fewer than two samples is refused.

    Parameters
    ----------
    time, iso, main : array_like
        Time (s), 405 nm and 465 nm signals.
    title : str, optional
        Window title.
    backend : str, optional
        Interactive Matplotlib backend used for the window; None keeps the
        current one.

    Returns
    -------
    list of [float, float] or None
        Ranges in the order they were selected, limited to the recording.
        None if the window was closed without pressing ``Run``.
    """
    previous = plt.get_backend()
    if backend:
        plt.switch_backend(backend)
    try:
        # default style: a notebook's plot settings (such as 600 dpi) would ruin the window
        with plt.style.context('default'):
            return _select(np.asarray(time), np.asarray(iso), np.asarray(main), title)
    finally:
        if backend:
            plt.switch_backend(previous)


def _select(time, iso, main, title):
    fig, ax = plt.subplots(figsize=(15, 6))
    fig.subplots_adjust(right=0.87)
    step = max(time.size // 20000, 1)  # plotting every sample makes zooming slow
    ax.plot(time[::step], iso[::step], color=(179 / 255, 0, 179 / 255), label='405 nm')
    ax.plot(time[::step], main[::step], color=(0, 128 / 255, 0), label='465 nm')
    instructions = f'{title}: click the start and end of each range'
    ax.set(xlabel='Time (s)', ylabel='mV', title=instructions)
    ax.legend(loc='upper right')

    tranges, shades, pending = [], [], []
    accepted = [False]
    marker, = ax.plot([], [], 'v', color='r', markeredgecolor='k', markersize=12,
                      transform=ax.get_xaxis_transform(), clip_on=False)

    def show_pending():
        marker.set_data(pending[:], [0.0] * len(pending))
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes is not ax or event.button != 1 or getattr(fig.canvas.toolbar, 'mode', ''):
            return
        pending.append(float(np.clip(event.xdata, time[0], time[-1])))
        if len(pending) == 2:
            lo, hi = sorted(pending)
            pending.clear()
            if any(lo <= end and hi >= start for start, end in tranges):
                ax.set_title(f'{instructions}\nRange refused: it overlaps another one', color='r')
            elif np.count_nonzero((time >= lo) & (time <= hi)) < 2:
                ax.set_title(f'{instructions}\nRange refused: too short', color='r')
            else:
                tranges.append([lo, hi])
                shades.append(ax.axvspan(lo, hi, alpha=0.3, color=plt.cm.tab10(len(shades) % 10)))
                ax.set_title(instructions, color='k')
        show_pending()

    def undo(_):
        pending.clear()
        ax.set_title(instructions, color='k')
        if tranges:
            tranges.pop()
            shades.pop().remove()
        show_pending()

    def clear(_):
        while tranges:
            undo(None)
        pending.clear()
        show_pending()

    def run(_):
        if tranges:
            accepted[0] = True
            plt.close(fig)

    buttons = []
    for label, bottom, callback in (('Clear', 0.55, clear), ('Undo', 0.47, undo), ('Run', 0.39, run)):
        button = Button(fig.add_axes([0.89, bottom, 0.09, 0.06]), label)
        button.on_clicked(callback)
        buttons.append(button)  # keep a reference, or the button stops working

    fig.canvas.mpl_connect('button_press_event', on_click)
    # A notebook kernel runs in the background, so Windows opens its windows behind the notebook:
    # raise this one above all others once, then let it be covered again
    window = getattr(fig.canvas.manager, 'window', None)
    if hasattr(window, 'attributes'):  # Tk
        window.attributes('-topmost', True)
        window.after(1000, lambda: window.winfo_exists() and window.attributes('-topmost', False))
    plt.show(block=True)
    return tranges if accepted[0] else None
