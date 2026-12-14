#!/usr/bin/env python3
"""
PAME with Physics‑Based Priors – Complete Experiment & Figure Generation
Concrete: Abrams' law (calibrated on 70% external split)
Soil:    Skempton correlation (fixed)
UCS:     Geopolymer power‑law (calibrated on 70% external split)
Synthetic: linear priors (as before)

Generates all figures (1‑11) and the Excel workbook.
"""

import os, sys, argparse, logging, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from openpyxl import Workbook

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")
OUTPUT_DIR = 'output_pame_physics'
FIG_DIR = os.path.join(OUTPUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

# =================== DATA LOADING =========================
def load_concrete():
    df = pd.read_csv('concrete_data.csv', header=0)
    df.columns = ['cement','blast_furnace_slag','fly_ash','water','superplasticizer',
                  'coarse_aggregate','fine_aggregate','age','strength']
    df = df.dropna()
    feat = ['cement','blast_furnace_slag','fly_ash','water','superplasticizer',
            'coarse_aggregate','fine_aggregate','age']
    X = df[feat].values.astype(np.float32)
    y = df['strength'].values.astype(np.float32)
    return X, y, feat

def load_soil():
    df = pd.read_csv('FGS_Cc_6_1432.csv')
    df.rename(columns={'PL_%':'PL','LL_%':'LL','PI_%':'PI','e':'e','w_%':'w','Cc':'Cc'}, inplace=True)
    df = df.dropna(subset=['LL','e','Cc'])
    if 'PI' in df.columns:
        df['PL'] = df['PL'].fillna(df['LL'] - df['PI'])
    feat = ['LL','PL','e','w']
    X = df[feat].values.astype(np.float32)
    y = df['Cc'].values.astype(np.float32)
    return X, y, feat

def load_ucs():
    df = pd.read_csv('UCs.csv')
    df.rename(columns={
        'compressives strength': 'strength',
        'FA': 'fa', 'Coarse aggregate': 'coarse_agg',
        'Super plasticizer': 'sp', 'Total water': 'total_water',
        'Sio2': 'sio2', 'Na2O': 'na2o'
    }, inplace=True)
    df['sio2_na2o'] = df['sio2'] / df['na2o']
    feat = ['fa','coarse_agg','total_water','sp','sio2_na2o']
    df = df.dropna(subset=feat+['strength'])
    X = df[feat].values.astype(np.float32)
    y = df['strength'].values.astype(np.float32)
    return X, y, feat

# =================== GATING NETWORK =======================
class GatingNetwork(nn.Module):
    def __init__(self, input_dim, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.net(x).squeeze(-1)

def train_gating(gating, X_scaled, y, phys, base_preds_cv, epochs=100, lr=0.001, patience=10):
    ds = TensorDataset(torch.tensor(X_scaled,dtype=torch.float32),
                       torch.tensor(y,dtype=torch.float32),
                       torch.tensor(phys,dtype=torch.float32),
                       torch.tensor(base_preds_cv,dtype=torch.float32))
    loader = DataLoader(ds, batch_size=32, shuffle=True)
    opt = optim.Adam(gating.parameters(), lr=lr)
    best_loss, best_state, no_improve = float('inf'), None, 0
    for ep in range(epochs):
        gating.train()
        tot = 0
        for xb, yb, yph, ydat in loader:
            xb,yb,yph,ydat = xb.to(DEVICE),yb.to(DEVICE),yph.to(DEVICE),ydat.to(DEVICE)
            opt.zero_grad()
            alpha = gating(xb)
            loss = nn.functional.mse_loss(alpha*yph + (1-alpha)*ydat, yb)
            loss.backward(); opt.step()
            tot += loss.item()*xb.size(0)
        avg = tot/len(ds)
        if avg < best_loss:
            best_loss = avg
            best_state = {k:v.cpu().clone() for k,v in gating.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience: break
    gating.load_state_dict(best_state)
    return gating

# =================== MODELS ===============================
def train_plain_xgb(X_tr, y_tr, X_val):
    m = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=SEED)
    m.fit(X_tr, y_tr)
    return m, m.predict(X_val)

def train_pr_xgb(X_tr, y_tr, X_val, phys_train, lam=0.1):
    y_mod = (y_tr + lam*phys_train)/(1+lam)
    m = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=SEED)
    m.fit(X_tr, y_mod)
    return m, m.predict(X_val)

def train_r_xgb(X_tr, y_tr, X_val, k=5):
    nbrs = NearestNeighbors(n_neighbors=min(k+1,len(X_tr))).fit(X_tr)
    dist, idx = nbrs.kneighbors(X_tr)
    y_knn_tr = np.array([np.average(y_tr[idx[i,1:]], weights=1/(dist[i,1:]+1e-8)) for i in range(len(X_tr))])
    X_tr_aug = np.hstack([X_tr, y_knn_tr.reshape(-1,1)])
    dist_v, idx_v = nbrs.kneighbors(X_val)
    y_knn_val = np.array([np.average(y_tr[idx_v[i,:k]], weights=1/(dist_v[i,:k]+1e-8)) for i in range(len(X_val))])
    X_val_aug = np.hstack([X_val, y_knn_val.reshape(-1,1)])
    m = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=SEED)
    m.fit(X_tr_aug, y_tr)
    return m, m.predict(X_val_aug)

def train_uq_xgb_full(X_tr, y_tr, X_val, phys_train, phys_val, n_ens=50):
    models = []
    for _ in range(n_ens):
        idx = np.random.choice(len(X_tr), size=len(X_tr), replace=True)
        Xb, yb = X_tr[idx], y_tr[idx]
        m = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=SEED)
        m.fit(Xb, yb)
        models.append(m)
    preds = np.array([m.predict(X_val) for m in models])
    mean = preds.mean(axis=0)
    std = preds.std(axis=0)
    rmse_phys = np.sqrt(mean_squared_error(y_tr, phys_train))
    alpha = std**2 / (std**2 + rmse_phys**2 + 1e-8)
    final_pred = alpha * phys_val + (1-alpha) * mean
    return models, final_pred

def train_pame(X_tr, y_tr, X_val, scaler=None, phys_func=None, cv_folds=5, return_gating=False):
    if scaler is None:
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
    else:
        X_tr_scaled = scaler.transform(X_tr)
    X_val_scaled = scaler.transform(X_val)
    phys_train = phys_func(*[X_tr[:, i] for i in range(X_tr.shape[1])])
    phys_val   = phys_func(*[X_val[:, i] for i in range(X_val.shape[1])])
    base = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=SEED)
    base.fit(X_tr_scaled, y_tr)
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    cv_preds = np.zeros_like(y_tr, dtype=float)
    for tr_idx, te_idx in kf.split(X_tr_scaled):
        model_cv = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=SEED)
        model_cv.fit(X_tr_scaled[tr_idx], y_tr[tr_idx])
        cv_preds[te_idx] = model_cv.predict(X_tr_scaled[te_idx])
    gating = GatingNetwork(X_tr.shape[1]).to(DEVICE)
    gating = train_gating(gating, X_tr_scaled, y_tr, phys_train, cv_preds)
    gating.eval()
    with torch.no_grad():
        alpha_val = gating(torch.tensor(X_val_scaled, dtype=torch.float32).to(DEVICE)).cpu().numpy()
    base_pred_val = base.predict(X_val_scaled)
    final = alpha_val * phys_val + (1-alpha_val) * base_pred_val
    if return_gating:
        return gating, base, final, scaler, X_tr_scaled
    return gating, base, final

# =================== METRICS & CV ==========================
def compute_metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    vaf = 1 - np.var(y_true - y_pred)/np.var(y_true) if np.var(y_true)>0 else np.nan
    return {'R2': r2, 'RMSE': rmse, 'MAE': mae, 'VAF': vaf}

def repeated_stratified_cv(X, y, n_splits=5, n_repeats=3):
    bins = pd.qcut(y, q=n_splits, labels=False, duplicates='drop')
    bins = np.asarray(bins, dtype=int)
    actual_splits = min(n_splits, len(np.unique(bins)))
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=SEED+rep)
        for train_idx, val_idx in skf.split(X, bins):
            yield train_idx, val_idx

def run_ablation_cv(domain, X, y, phys_func):
    cv_splits = list(repeated_stratified_cv(X, y))
    results = {m:[] for m in ['Plain XGBoost','PR‑XGBoost','R‑XGBoost','UQ‑XGBoost','PAME']}
    for train_idx, val_idx in cv_splits:
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        phys_tr = phys_func(*[X_tr[:, i] for i in range(X_tr.shape[1])])
        phys_val = phys_func(*[X_val[:, i] for i in range(X_val.shape[1])])
        scaler = StandardScaler().fit(X_tr)

        _, pred_plain = train_plain_xgb(X_tr, y_tr, X_val)
        results['Plain XGBoost'].append(compute_metrics(y_val, pred_plain))

        _, pred_pr = train_pr_xgb(X_tr, y_tr, X_val, phys_tr, lam=0.1)
        results['PR‑XGBoost'].append(compute_metrics(y_val, pred_pr))

        _, pred_r = train_r_xgb(X_tr, y_tr, X_val)
        results['R‑XGBoost'].append(compute_metrics(y_val, pred_r))

        _, pred_uq = train_uq_xgb_full(X_tr, y_tr, X_val, phys_tr, phys_val)
        results['UQ‑XGBoost'].append(compute_metrics(y_val, pred_uq))

        _, _, pred_pame = train_pame(X_tr, y_tr, X_val, scaler=scaler, phys_func=phys_func)
        results['PAME'].append(compute_metrics(y_val, pred_pame))

    agg = {}
    for name, metrics_list in results.items():
        df = pd.DataFrame(metrics_list)
        agg[name] = {'mean':df.mean(), 'std':df.std()}
    return agg

def size_sensitivity(domain, X, y, sizes, phys_func, n_reps=10):
    rows = []
    for size in sizes:
        for rep in range(n_reps):
            idx = np.random.choice(len(y), size=min(size,len(y)), replace=False)
            X_sub, y_sub = X[idx], y[idx]
            X_tr, X_val, y_tr, y_val = train_test_split(X_sub, y_sub, test_size=0.3, random_state=SEED+rep)
            scaler = StandardScaler().fit(X_tr)
            _, pred_plain = train_plain_xgb(X_tr, y_tr, X_val)
            r2_plain = r2_score(y_val, pred_plain)
            _, _, pred_pame = train_pame(X_tr, y_tr, X_val, scaler=scaler, phys_func=phys_func)
            r2_pame = r2_score(y_val, pred_pame)
            phys_tr = phys_func(*[X_tr[:, i] for i in range(X_tr.shape[1])])
            phys_val = phys_func(*[X_val[:, i] for i in range(X_val.shape[1])])
            _, pred_uq = train_uq_xgb_full(X_tr, y_tr, X_val, phys_tr, phys_val)
            r2_uq = r2_score(y_val, pred_uq)
            rows.append({'size':size,'rep':rep,'model':'Plain XGBoost','R2':r2_plain})
            rows.append({'size':size,'rep':rep,'model':'PAME','R2':r2_pame})
            rows.append({'size':size,'rep':rep,'model':'UQ‑XGBoost','R2':r2_uq})
    df = pd.DataFrame(rows)
    return df

def synthetic_prior_quality():
    logger.info("=== Synthetic prior quality ===")
    np.random.seed(SEED)
    N = 500
    x1 = np.random.uniform(-3,3,N).astype(np.float32)
    x2 = np.random.uniform(-3,3,N).astype(np.float32)
    X = np.column_stack([x1,x2])
    y_true = 3*x1 + 2*x2 + 1.5*x1**2 + 1.0*x2**2 + 0.8*x1*x2
    noise = np.random.normal(0,1.0,N).astype(np.float32)
    y = y_true + noise
    priors = {
        'R²≈0.45': lambda X_: 3*X_[:,0] + 2*X_[:,1],
        'R²≈0.30': lambda X_: 2.5*X_[:,0] + 1.5*X_[:,1],
        'R²≈0.10': lambda X_: 1.0*X_[:,0] + 0.5*X_[:,1],
    }
    sizes = [20,50,100,200,500]
    rows = []
    for label, phys_fn in priors.items():
        def prior_wrapper(*args):
            X_arr = np.column_stack(args)
            return phys_fn(X_arr)
        for size in sizes:
            for rep in range(10):
                idx = np.random.choice(N, size=size, replace=False)
                X_sub, y_sub = X[idx], y[idx]
                X_tr, X_val, y_tr, y_val = train_test_split(X_sub, y_sub, test_size=0.3, random_state=SEED+rep)
                scaler = StandardScaler().fit(X_tr)
                _, _, pred_pame = train_pame(X_tr, y_tr, X_val, scaler=scaler, phys_func=prior_wrapper)
                r2_pame = r2_score(y_val, pred_pame)
                _, pred_plain = train_plain_xgb(X_tr, y_tr, X_val)
                r2_plain = r2_score(y_val, pred_plain)
                rows.append({'size':size, 'prior':label, 'model':'PAME','R2':r2_pame})
                rows.append({'size':size, 'prior':label, 'model':'Plain XGBoost','R2':r2_plain})
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1,3, figsize=(18,5))
    for ax, (prior_name, prior_df) in zip(axes, df.groupby('prior')):
        sns.lineplot(data=prior_df, x='size', y='R2', hue='model', marker='o', err_style='band', ax=ax)
        ax.set_title(prior_name)
    plt.suptitle('PAME robustness to prior quality')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig6_prior_quality.png'), dpi=300)
    plt.close()
    return df

# =================== FIGURE GENERATION =====================
def plot_combined_size_sensitivity(size_data, domains):
    """Figure 3: 2x2 panel of size sensitivity."""
    fig, axes = plt.subplots(2,2, figsize=(14,10))
    for ax, (dom, df) in zip(axes.flatten(), zip(domains, size_data)):
        sns.lineplot(data=df, x='size', y='R2', hue='model', marker='o', err_style='band', ax=ax)
        ax.set_title(dom, fontweight='bold')
        ax.set_xlabel('Training size')
        ax.set_ylabel('R²')
        if dom != 'Concrete' and ax.get_legend() is not None:
            ax.get_legend().remove()
    for extra_ax in axes.flatten()[len(domains):]:
        extra_ax.axis('off')
    plt.suptitle('Figure 3: Size sensitivity across domains', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig3_size_sensitivity_combined.png'), dpi=300)
    plt.close()

def plot_gating_histograms(X, y, phys_func, domain):
    """Figure 4: Gating coefficient histograms for three training sizes."""
    X_tr_full, X_te, y_tr_full, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    sizes = [30, 150, len(X_tr_full)]
    fig, axes = plt.subplots(1,3, figsize=(15,4))
    for ax, size in zip(axes, sizes):
        idx = np.random.choice(len(X_tr_full), size=min(size, len(X_tr_full)), replace=False)
        X_sub, y_sub = X_tr_full[idx], y_tr_full[idx]
        scaler = StandardScaler().fit(X_sub)
        gating, _, _, _, _ = train_pame(X_sub, y_sub, X_sub, scaler=scaler, phys_func=phys_func, return_gating=True)
        X_sub_scaled = scaler.transform(X_sub)
        gating.eval()
        with torch.no_grad():
            alphas = gating(torch.tensor(X_sub_scaled, dtype=torch.float32).to(DEVICE)).cpu().numpy()
        ax.hist(alphas, bins=20, range=(0,1), color='steelblue', edgecolor='white')
        ax.axvline(np.mean(alphas), color='red', linestyle='--')
        ax.set_title(f'{domain} (n={size})')
    plt.suptitle('Figure 4: Gating coefficient distribution')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f'fig4_gating_hist_{domain}.png'), dpi=300)
    plt.close()

def plot_ablation_heatmap(ablation_results):
    """Figure 5: Heatmap of mean R² per model per domain."""
    domains = list(ablation_results.keys())
    models = ['Plain XGBoost','PR‑XGBoost','R‑XGBoost','UQ‑XGBoost','PAME']
    data = np.zeros((len(domains), len(models)))
    for i, dom in enumerate(domains):
        for j, m in enumerate(models):
            data[i,j] = ablation_results[dom][m]['mean']['R2']
    plt.figure(figsize=(10,6))
    sns.heatmap(data, annot=True, fmt='.3f', xticklabels=models, yticklabels=domains, cmap='RdYlGn')
    plt.title('Figure 5: Ablation heatmap – mean R²')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'fig5_ablation_heatmap.png'), dpi=300)
    plt.close()

def plot_calibration_curve(X, y, phys_func, domain):
    """Figure 7: Calibration curve for bootstrapped ensemble (UQ‑XGBoost)."""
    logger.info(f"Calibration curve – {domain}")
    X_tr_full, X_test, y_tr_full, y_test = train_test_split(X, y, test_size=0.3, random_state=SEED)
    X_train, X_cal, y_train, y_cal = train_test_split(X_tr_full, y_tr_full, test_size=0.2, random_state=SEED)
    phys_train = phys_func(*[X_train[:, i] for i in range(X_train.shape[1])])
    phys_cal   = phys_func(*[X_cal[:, i] for i in range(X_cal.shape[1])])
    phys_test  = phys_func(*[X_test[:, i] for i in range(X_test.shape[1])])

    models, _ = train_uq_xgb_full(X_train, y_train, X_cal, phys_train, phys_cal, n_ens=50)

    preds_cal = np.array([m.predict(X_cal) for m in models])
    mean_cal = preds_cal.mean(axis=0)
    std_cal = preds_cal.std(axis=0)
    best_factor, best_diff = 1.0, float('inf')
    for factor in np.linspace(0.5, 3.0, 51):
        half = 1.96 * factor * std_cal
        cov = np.mean((y_cal >= mean_cal - half) & (y_cal <= mean_cal + half))
        diff = abs(cov - 0.95)
        if diff < best_diff:
            best_diff, best_factor = diff, factor

    preds_test = np.array([m.predict(X_test) for m in models])
    mean_test = preds_test.mean(axis=0)
    std_test = preds_test.std(axis=0)

    levels = np.arange(0.1, 1.0, 0.1)
    coverages = []
    for lv in levels:
        z = np.sqrt(2) * float(torch.erfinv(torch.tensor(lv)).item())
        hw = z * best_factor * std_test
        cov = np.mean((y_test >= mean_test - hw) & (y_test <= mean_test + hw))
        coverages.append(cov)

    plt.figure(figsize=(7,7))
    plt.plot(levels, coverages, 'o-', label='Recalibrated')
    plt.plot([0,1], [0,1], 'k--', label='Perfect calibration')
    plt.xlabel('Nominal confidence level')
    plt.ylabel('Empirical coverage')
    plt.title(f'Figure 7: Calibration curve – {domain}')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f'fig7_calibration_{domain}.png'), dpi=300)
    plt.close()

def plot_prediction_intervals(X, y, phys_func, domain):
    """Figure 8: Prediction intervals for sorted test samples."""
    logger.info(f"Prediction intervals – {domain}")
    X_tr_full, X_test, y_tr_full, y_test = train_test_split(X, y, test_size=0.3, random_state=SEED)
    X_train, X_cal, y_train, y_cal = train_test_split(X_tr_full, y_tr_full, test_size=0.2, random_state=SEED)
    phys_train = phys_func(*[X_train[:, i] for i in range(X_train.shape[1])])
    phys_cal   = phys_func(*[X_cal[:, i] for i in range(X_cal.shape[1])])
    phys_test  = phys_func(*[X_test[:, i] for i in range(X_test.shape[1])])

    models, _ = train_uq_xgb_full(X_train, y_train, X_cal, phys_train, phys_cal, n_ens=50)
    preds_cal = np.array([m.predict(X_cal) for m in models])
    mean_cal = preds_cal.mean(axis=0)
    std_cal = preds_cal.std(axis=0)
    best_factor = 1.0
    best_diff = float('inf')
    for factor in np.linspace(0.5, 3.0, 51):
        half = 1.96 * factor * std_cal
        cov = np.mean((y_cal >= mean_cal - half) & (y_cal <= mean_cal + half))
        diff = abs(cov - 0.95)
        if diff < best_diff:
            best_diff, best_factor = diff, factor

    preds_test = np.array([m.predict(X_test) for m in models])
    mean_test = preds_test.mean(axis=0)
    std_test = preds_test.std(axis=0)
    half_ci = 1.96 * best_factor * std_test
    idx_sort = np.argsort(y_test)

    plt.figure(figsize=(12, 5))
    plt.errorbar(range(len(y_test)), mean_test[idx_sort], yerr=half_ci[idx_sort],
                 fmt='o', capsize=3, alpha=0.6, label='95% PI')
    plt.plot(range(len(y_test)), y_test[idx_sort], 'k*', markersize=8, label='True value')
    plt.xlabel('Test sample (sorted by true value)')
    plt.ylabel('Target')
    plt.title(f'Figure 8: Prediction intervals – {domain}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f'fig8_pi_{domain}.png'), dpi=300)
    plt.close()

def shap_swarm_gating(X, y, phys_func, feature_names, domain):
    """
    Figure 9: SHAP swarm plot for the gating network.
    Uses a numpy‑backed wrapper to avoid PyTorch / DeepExplainer issues.
    """
    from sklearn.neural_network import MLPRegressor
    logger.info(f"Computing SHAP for {domain} gating network...")
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    gating, _, _, _, _ = train_pame(X, y, X, scaler=scaler, phys_func=phys_func, return_gating=True)
    gating.eval()
    with torch.no_grad():
        alpha_true = gating(torch.tensor(X_scaled, dtype=torch.float32).to(DEVICE)).cpu().numpy()
    surrogate = MLPRegressor(hidden_layer_sizes=(32, 32), activation='relu',
                             max_iter=500, random_state=SEED)
    surrogate.fit(X_scaled, alpha_true)
    explainer = shap.Explainer(surrogate.predict, X_scaled[:100])
    shap_values = explainer(X_scaled[:200])
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values.values, X_scaled[:200], feature_names=feature_names, show=False)
    plt.title(f'Figure 9: SHAP swarm – Gating Network ({domain})')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f'fig9_shap_gating_{domain}.png'), dpi=300, bbox_inches='tight')
    plt.close()

# =================== MAIN ==================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-concrete', action='store_true')
    parser.add_argument('--skip-soil', action='store_true')
    parser.add_argument('--skip-ucs', action='store_true')
    parser.add_argument('--skip-synthetic', action='store_true')
    args = parser.parse_args()

    wb = Workbook(); wb.remove(wb.active)
    ablation_results = {}
    size_data = []

    # ----- Concrete (Abrams, external calibration) -----
    if not args.skip_concrete:
        X, y, feat = load_concrete()
        X_ext, X_use, y_ext, y_use = train_test_split(X, y, test_size=0.3, random_state=999)
        wc_ext = X_ext[:, 3] / (X_ext[:, 0] + 1e-8)
        coeffs = np.polyfit(np.log(wc_ext), np.log(y_ext), 1)
        A_conc, B_conc = np.exp(coeffs[1]), coeffs[0]
        def concrete_prior(cement, slag, fly_ash, water, sp, ca, fa, age):
            wc = water / (cement + 1e-8)
            return A_conc * np.power(wc, B_conc)
        phys_func = concrete_prior
        # ---- diagnostic ----
        prior_pred = phys_func(*[X_use[:, i] for i in range(X_use.shape[1])])
        r2_prior = r2_score(y_use, prior_pred)
        logger.info(f"Concrete physics prior R² on test set = {r2_prior:.4f}")
        # ---- end diagnostic ----
        res = run_ablation_cv('Concrete', X_use, y_use, phys_func)
        ablation_results['Concrete'] = res
        sizes = [50,100,200,500,len(X_use)]
        df_ss = size_sensitivity('Concrete', X_use, y_use, sizes, phys_func)
        size_data.append(df_ss)
        for name, data in res.items():
            ws = wb.create_sheet(f'Conc_{name}')
            ws.append(['Metric','Mean','Std'])
            for m in ['R2','RMSE','MAE','VAF']:
                ws.append([m, data['mean'][m], data['std'][m]])
        ws_ss = wb.create_sheet('Conc_SizeSens')
        ws_ss.append(list(df_ss.columns))
        for row in df_ss.itertuples(index=False): ws_ss.append(list(row))
        plot_gating_histograms(X_use, y_use, phys_func, 'Concrete')
        shap_swarm_gating(X_use, y_use, phys_func, feat, 'Concrete')
        plot_calibration_curve(X_use, y_use, phys_func, 'Concrete')
        plot_prediction_intervals(X_use, y_use, phys_func, 'Concrete')

    # ----- Soil (Skempton) -----
    if not args.skip_soil:
        X, y, feat = load_soil()
        def soil_prior(LL, PL, e, w): return 0.007 * (LL - 10.0)
        phys_func = soil_prior
        # ---- diagnostic ----
        prior_pred = phys_func(*[X[:, i] for i in range(X.shape[1])])
        r2_prior = r2_score(y, prior_pred)
        logger.info(f"Soil physics prior R² on test set = {r2_prior:.4f}")
        # ---- end diagnostic ----
        res = run_ablation_cv('Soil', X, y, phys_func)
        ablation_results['Soil'] = res
        sizes = [50,100,200,500,len(X)]
        df_ss = size_sensitivity('Soil', X, y, sizes, phys_func)
        size_data.append(df_ss)
        for name, data in res.items():
            ws = wb.create_sheet(f'Soil_{name}')
            ws.append(['Metric','Mean','Std'])
            for m in ['R2','RMSE','MAE','VAF']:
                ws.append([m, data['mean'][m], data['std'][m]])
        ws_ss = wb.create_sheet('Soil_SizeSens')
        ws_ss.append(list(df_ss.columns))
        for row in df_ss.itertuples(index=False): ws_ss.append(list(row))
        plot_gating_histograms(X, y, phys_func, 'Soil')
        shap_swarm_gating(X, y, phys_func, feat, 'Soil')
        plot_calibration_curve(X, y, phys_func, 'Soil')
        plot_prediction_intervals(X, y, phys_func, 'Soil')

    # ----- UCS (geopolymer power‑law) -----
    if not args.skip_ucs:
        X, y, feat = load_ucs()
        X_ext, X_use, y_ext, y_use = train_test_split(X, y, test_size=0.3, random_state=999)
        wb_ext = X_ext[:, 2] / (X_ext[:, 0] + 1e-8)
        sio2_na2o_ext = X_ext[:, 4]
        X_log = np.column_stack([np.log(wb_ext), np.log(sio2_na2o_ext)])
        coeffs = np.linalg.lstsq(np.column_stack([np.ones_like(wb_ext), X_log]),
                                 np.log(y_ext), rcond=None)[0]
        A_ucs, B_ucs, C_ucs = np.exp(coeffs[0]), coeffs[1], coeffs[2]
        def ucs_prior(fa, coarse_agg, total_water, sp, sio2_na2o):
            wb = total_water / (fa + 1e-8)
            return A_ucs * np.power(wb, B_ucs) * np.power(sio2_na2o, C_ucs)
        phys_func = ucs_prior
        # ---- diagnostic ----
        prior_pred = phys_func(*[X_use[:, i] for i in range(X_use.shape[1])])
        r2_prior = r2_score(y_use, prior_pred)
        logger.info(f"UCS physics prior R² on test set = {r2_prior:.4f}")
        # ---- end diagnostic ----
        res = run_ablation_cv('UCS', X_use, y_use, phys_func)
        ablation_results['UCS'] = res
        sizes = [20,40,60,80,100,len(X_use)]
        df_ss = size_sensitivity('UCS', X_use, y_use, sizes, phys_func)
        size_data.append(df_ss)
        for name, data in res.items():
            ws = wb.create_sheet(f'UCS_{name}')
            ws.append(['Metric','Mean','Std'])
            for m in ['R2','RMSE','MAE','VAF']:
                ws.append([m, data['mean'][m], data['std'][m]])
        ws_ss = wb.create_sheet('UCS_SizeSens')
        ws_ss.append(list(df_ss.columns))
        for row in df_ss.itertuples(index=False): ws_ss.append(list(row))
        plot_gating_histograms(X_use, y_use, phys_func, 'UCS')
        shap_swarm_gating(X_use, y_use, phys_func, feat, 'UCS')
        plot_calibration_curve(X_use, y_use, phys_func, 'UCS')
        plot_prediction_intervals(X_use, y_use, phys_func, 'UCS')

    # ----- Combined figures -----
    if len(size_data) == 3:
        plot_combined_size_sensitivity(size_data, ['Concrete','Soil','UCS'])
    if ablation_results:
        plot_ablation_heatmap(ablation_results)

    # ----- Synthetic -----
    if not args.skip_synthetic:
        df_syn = synthetic_prior_quality()
        ws_syn = wb.create_sheet('Synthetic')
        ws_syn.append(list(df_syn.columns))
        for row in df_syn.itertuples(index=False): ws_syn.append(list(row))

    wb.save(os.path.join(OUTPUT_DIR, 'results_physics_based.xlsx'))
    logger.info("All experiments and figures completed.")

if __name__ == '__main__':
    main()
