# PAME: Physics-Aware Mixture of Experts for Geomechanics & Materials

Code-only repository implementing a **Physics-Aware Mixture of Experts (PAME)** framework that dynamically blends closed-form physical priors with gradient-boosted trees via a learned PyTorch gating network $\alpha(\mathbf{x}) \in [0, 1]$.

![PAME Adaptive Gating Stress Test Demo](docs/demo_figure.png)
*Synthetic demonstration: learned physics-expert gate weight $\alpha(\mathbf{x})$ adapting across strong, moderate, and degraded priors (left) and test RMSE comparison against Physical Prior and Plain GBDT baselines (right).*

## Domains & Physical Priors
- **Concrete Strength:** Externally calibrated Abrams' water-to-cement power law.
- **Soil Compression Index ($C_c$):** Skempton's liquid-limit correlation ($0.007(\text{LL} - 10)$).
- **Geopolymer UCS:** Externally calibrated water-to-binder and $\text{SiO}_2/\text{Na}_2\text{O}$ power law.
- **Synthetic Stress Tests:** Controlled prior-quality degradation benchmarks ($R^2 \approx 0.45, 0.30, 0.10$), runnable without external CSVs.

Also includes `scripts/plot_cbeu_adaptivity.py` for generating Conformal/Bootstrap Ensemble Uncertainty (CBEU) flyrock interval-width adaptivity diagnostics.

## Usage

```bash
pip install -r requirements.txt
# Run synthetic prior-quality experiment immediately (no CSVs required):
python src/run_pame.py --skip-concrete --skip-soil --skip-ucs

# Run full multi-domain benchmark (with concrete_data.csv, FGS_Cc_6_1432.csv, UCs.csv):
python src/run_pame.py
```
