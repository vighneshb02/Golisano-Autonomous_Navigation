"""Click a robot pose on the map (position, then the direction it faces)."""
import math

import matplotlib.pyplot as plt
import numpy as np


def to_world(m, col, row):
    # matplotlib puts pixel centers on whole numbers, our pixel i covers [i, i+1)
    return (col + 0.5) * m.res, (m.h - (row + 0.5)) * m.res


def to_image(m, x, y):
    return x / m.res - 0.5, m.h - y / m.res - 0.5


def pick_pose(m, title, markers=(), center=None):
    """
    Let the user click a pose; return (x, y, yaw) or None if skipped.

    Click 1 = where the robot is, click 2 = a point it faces. Enter = done, Esc = skip.
    markers: (x, y, yaw, color, label) drawn as arrows for reference.
    Use the toolbar magnifier to zoom (clicks are ignored while it's on).
    """
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.imshow(m.img, cmap='gray', interpolation='nearest')
    ax.set_title(title + '\nclick position, then the facing direction. Enter = done, '
                 'Esc = skip', fontsize=10)
    for x, y, yaw, color, label in markers:
        c, r = to_image(m, x, y)
        ax.annotate('', xy=(c + 25 * math.cos(yaw), r - 25 * math.sin(yaw)), xytext=(c, r),
                    arrowprops={'arrowstyle': '->', 'color': color, 'lw': 2})
        ax.plot(c, r, 'o', color=color, markersize=5, label=label)
    if markers:
        ax.legend(loc='upper left', fontsize=8)
    if center is not None:
        c, r = to_image(m, *center)
        ax.set_xlim(c - 250, c + 250)
        ax.set_ylim(r + 250, r - 250)
    clicks, drawn, result = [], [], {'pose': None, 'skip': False}

    def on_click(ev):
        if ev.inaxes != ax or ev.button != 1:
            return
        if fig.canvas.toolbar is not None and fig.canvas.toolbar.mode != '':
            return
        if len(clicks) == 2:
            clicks.clear()
            for d in drawn:
                d.remove()
            drawn.clear()
        clicks.append((ev.xdata, ev.ydata))
        c0, r0 = clicks[0]
        if len(clicks) == 1:
            drawn.append(ax.plot(c0, r0, 'o', color='lime', markersize=7)[0])
            x, y = to_world(m, c0, r0)
            ok = not m.occ[int(r0), int(c0)]
            print(f'  position x={x:.3f} y={y:.3f}' + ('' if ok else '  (WARNING: a wall pixel)'))
        else:
            c1, r1 = clicks[1]
            yaw = math.atan2(-(r1 - r0), c1 - c0)
            drawn.append(ax.annotate('', xy=(c1, r1), xytext=(c0, r0),
                                     arrowprops={'arrowstyle': '->', 'color': 'lime', 'lw': 2}))
            x, y = to_world(m, c0, r0)
            snap = 90 * round(math.degrees(yaw) / 90)
            print(f'  heading {math.degrees(yaw):.1f} deg (nearest 90: {snap:.0f}). '
                  'Press Enter to accept, or click again.')
            result['pose'] = (x, y, yaw)
        fig.canvas.draw_idle()

    def on_key(ev):
        if ev.key == 'enter' and result['pose'] is not None:
            plt.close(fig)
        elif ev.key == 'escape':
            result['skip'] = True
            plt.close(fig)

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()
    return None if result['skip'] else result['pose']


def snap_yaw(yaw):
    """Yaw rounded to the nearest 90 deg (handy when the robot is lined up with a wall)."""
    return float(np.radians(90 * round(math.degrees(yaw) / 90)))
