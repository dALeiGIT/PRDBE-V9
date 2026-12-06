# -*- coding: utf-8 -*-
"""Figure 9: cross-substrate isomorphism of state response and renormalisation."""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'font.size': 8,
    'axes.linewidth': 0.7,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'xtick.major.size': 2.6,
    'ytick.major.size': 2.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300,
})

BLUE = '#1f3b73'
TEAL = '#2b7a78'
RED = '#8c2f39'
OCHRE = '#8a6d3b'
GREY = '#5a5a5a'

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.95),
                               gridspec_kw={'width_ratios': [1.0, 1.05], 'wspace': 0.44})

# ---------------------------------------------------------------- panel a
systems = ['EEG\n(three brains)', 'GPT-2\n(three agents)', 'LSTM\n(three agents)']
low = np.array([120.0, 380.0, 0.0017])
high = np.array([168.0, 605.0, 0.0089])
colors = [BLUE, TEAL, RED]
labels = ['120 → 168', '380 → 605', '0.0017 → 0.0089']
txt_y = [300, 1000, 0.045]

for i, (a, b, c) in enumerate(zip(low, high, colors)):
    ax1.plot([i - 0.13, i + 0.13], [a, b], color=c, lw=1.4, zorder=2, solid_capstyle='round')
    ax1.plot(i - 0.13, a, 'o', ms=4.4, mfc='white', mec=c, mew=1.1, zorder=3)
    ax1.plot(i + 0.13, b, 'o', ms=4.4, mfc=c, mec=c, mew=1.1, zorder=3)
    ax1.text(i, txt_y[i], labels[i], fontsize=6.3, color=GREY, ha='center', va='bottom')

ax1.set_yscale('log')
ax1.set_ylim(1.1e-3, 4e3)
ax1.set_xlim(-0.62, 2.62)
ax1.set_ylabel(r'$\beta_2$ cavity count (log scale)')
ax1.set_xticks(range(3))
ax1.set_xticklabels(systems, fontsize=7.2)
ax1.set_yticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1000])
ax1.yaxis.set_major_formatter(FuncFormatter(
    lambda v, p: '1' if abs(v - 1) < 1e-9 else ('10$^{%d}$' % int(round(np.log10(v))))))
ax1.tick_params(axis='x', length=0, pad=4)
ax1.text(0.025, 0.965, 'a', transform=ax1.transAxes, fontsize=10, fontweight='bold', va='top')

# ---------------------------------------------------------------- panel b
data = {
    'EEG':      ([1.00, 0.79, 0.23], BLUE, 'o', '-'),
    'GPT-2':    ([1.00, 2.00, 0.74], TEAL, 's', '--'),
    'LSTM':     ([1.00, 1.01, 0.35], RED, '^', '-.'),
    'Kuramoto': ([1.00, 1.00, 0.31], OCHRE, 'D', ':'),
}
x = np.arange(3)
for name, (vals, c, m, ls) in data.items():
    ax2.plot(x, vals, ls, color=c, lw=1.0, marker=m, ms=4.2,
             mfc='white', mec=c, mew=1.0, label=name)

ax2.axhline(1.0, color='#b8b8b8', lw=0.6, ls=(0, (1, 2)), zorder=0)
ax2.set_xticks(x)
ax2.set_xticklabels(['sum of\nsingle agents', 'sum of\npairwise', 'three-agent\njoint'])
ax2.set_ylabel(r'$\beta_2$ normalised to single-agent sum')
ax2.set_ylim(0, 2.45)
ax2.set_xlim(-0.3, 2.3)
ax2.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
ax2.tick_params(axis='x', length=0, pad=4, labelsize=7.2)
ax2.legend(frameon=False, fontsize=6.6, loc='upper right', handlelength=2.2,
           borderaxespad=0.15, labelspacing=0.22, handletextpad=0.5)
ax2.text(0.025, 0.965, 'b', transform=ax2.transAxes, fontsize=10, fontweight='bold', va='top')

fig.subplots_adjust(left=0.085, right=0.985, top=0.94, bottom=0.175)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures',
                   'Fig9_cross_substrate_synthesis.png')
fig.savefig(OUT,
            dpi=400, facecolor='white')
print('saved')
