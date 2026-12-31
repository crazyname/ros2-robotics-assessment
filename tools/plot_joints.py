"""Plot phase goals and measured feedback from pickup's trace_file."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    t = np.array([int(r['stamp_ns']) for r in rows])
    t = (t-t[0])*1e-9
    fig, axes = plt.subplots(4, 2, figsize=(11, 7), sharex=True, layout='constrained')
    axes[0, 0].set_title('Phase endpoint and measured angle (rad)')
    axes[0, 1].set_title('Measured velocity (rad/s)')
    passed = True
    for i, (lower, upper) in enumerate([(-3.14, 3.14), (-1.5, 1.5), (-1.5, 1.4), (-1.7, 1.97)]):
        goal, actual, velocity = [
            np.array([float(r[f'arm_{i+1}_joint_{name}'] or 'nan') for r in rows])
            for name in ('goal', 'actual', 'velocity')]
        peak = np.max(np.abs(velocity))
        ok = lower <= actual.min() <= actual.max() <= upper and peak <= 2
        passed &= bool(ok)
        print(f'J{i+1}: [{actual.min():.5f}, {actual.max():.5f}] peak={peak:.5f} ok={ok}')
        left, right = axes[i]
        left.step(t, goal, where='post', color='#dc7934', linestyle='--', label='goal')
        left.plot(t, actual, color='#175691', label='actual')
        left.set_ylabel(f'Joint {i+1}')
        right.plot(t, velocity, color='#007970')
        for ax in (left, right):
            ax.grid(alpha=.2)
            for j in range(1, len(rows)):
                if rows[j]['phase'] != rows[j-1]['phase']:
                    ax.axvline(t[j], color='#505050', alpha=.3)
                    if i == 0:
                        ax.text(t[j], .9, rows[j]['phase'], transform=ax.get_xaxis_transform(), va='top')
    axes[1, 0].legend(loc='lower right')
    fig.supxlabel('Simulation time from first sample (s)')
    fig.savefig(path.with_suffix('.png'), dpi=140)
    if not passed:
        raise SystemExit('Measured limit violation')


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
