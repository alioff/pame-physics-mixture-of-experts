"""
Corrected adaptivity figure: width vs predicted flyrock (weak) and width vs ensemble σ (perfect).
Uses real output from cbeu_flyrock.xlsx.
"""

import pandas as pd
import numpy as np
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# Load real data
parser = argparse.ArgumentParser()
parser.add_argument("--input", default="cbeu_flyrock.xlsx")
parser.add_argument("--output", default="Figure3_adaptivity.png")
args = parser.parse_args()
data = pd.read_excel(args.input)
y_pred = data['CBEU_Median'].values
width = data['Width'].values
sigma = data['Ensemble_Std'].values

r_width_pred = np.corrcoef(y_pred, width)[0, 1]
r_width_sigma = np.corrcoef(sigma, width)[0, 1]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Panel 1: Width vs predicted flyrock
ax1.scatter(y_pred, width, color='#2c7bb6', alpha=0.7, edgecolors='k', linewidth=0.3)
z1 = np.polyfit(y_pred, width, 1)
ax1.plot(np.sort(y_pred), np.poly1d(z1)(np.sort(y_pred)), '--', color='black', linewidth=2)
ax1.set_xlabel('CBEU median predicted flyrock (m)')
ax1.set_ylabel('90% interval width (m)')
ax1.set_title(f'Width vs. predicted distance\nPearson r = {r_width_pred:.2f}')
ax1.text(0.05, 0.9, f'r = {r_width_pred:.2f}', transform=ax1.transAxes, fontsize=11,
         bbox=dict(facecolor='white', alpha=0.8))

# Panel 2: Width vs ensemble std
ax2.scatter(sigma, width, color='#d7191c', alpha=0.7, edgecolors='k', linewidth=0.3)
z2 = np.polyfit(sigma, width, 1)
ax2.plot(np.sort(sigma), np.poly1d(z2)(np.sort(sigma)), '--', color='black', linewidth=2)
ax2.set_xlabel('Ensemble standard deviation σ (m)')
ax2.set_ylabel('90% interval width (m)')
ax2.set_title(f'Width vs. ensemble σ\nPearson r = {r_width_sigma:.2f}')
ax2.text(0.05, 0.9, f'r = {r_width_sigma:.2f}', transform=ax2.transAxes, fontsize=11,
         bbox=dict(facecolor='white', alpha=0.8))

fig.suptitle('Adaptivity of CBEU Prediction Intervals (Test Set)', y=1.02)
plt.tight_layout()
plt.savefig(args.output, dpi=300, bbox_inches='tight')
plt.close(fig)
print('Saved:', args.output)
