"""
Algorithme de Robbins-Monro : estimation de la médiane d'une loi Gamma(2, 1).

On cherche le zéro de h(x) = F(x) - 1/2, où F est la fonction de répartition.
On ne connaît pas F, mais on sait simuler Y ~ Gamma(2) : 1{Y < x} est alors
un estimateur sans biais de F(x). La récurrence

    x_{n+1} = x_n - gamma_{n+1} * (1{Y_{n+1} < x_n} - 1/2),     gamma_n = C / n^a

converge presque sûrement vers la médiane m dès que
    sum gamma_n = +inf  et  sum gamma_n^2 < +inf,   soit  1/2 < a <= 1.

Le script produit trois figures dans figures/ :
  1. la loi Gamma(2) (histogramme et densité) ;
  2. une trajectoire de l'algorithme ;
  3. l'erreur quadratique moyenne en fonction de n pour plusieurs pas,
     avec la moyennisation de Polyak-Ruppert.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gamma

rng = np.random.default_rng(0)          # graine fixée : résultats reproductibles
FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

SHAPE = 2                               # paramètre de forme de la loi Gamma
MEDIAN = gamma.median(SHAPE)            # valeur exacte, pour comparer (~1.678)
F_M = gamma.pdf(MEDIAN, SHAPE)          # densité en la médiane (~0.313)


# ----------------------------------------------------------------------------
# 1. La loi Gamma(2) : histogramme d'un échantillon et densité théorique
# ----------------------------------------------------------------------------
z = rng.gamma(SHAPE, size=10_000)
x = np.linspace(0, 8, 200)
plt.figure(figsize=(6, 3.5))
plt.hist(z, bins=50, density=True, alpha=0.6, label="échantillon (n = 10 000)")
plt.plot(x, gamma.pdf(x, SHAPE), label="densité Gamma(2)")
plt.axvline(MEDIAN, color="tab:orange", ls="--", label=f"médiane = {MEDIAN:.3f}")
plt.legend()
plt.title("Loi Gamma(2, 1)")
plt.tight_layout()
plt.savefig(FIG / "rm_loi_gamma.png", dpi=150)
plt.close()


# ----------------------------------------------------------------------------
# 2. L'algorithme, vectorisé : R trajectoires indépendantes simulées en parallèle
# ----------------------------------------------------------------------------
def robbins_monro(n_iter, C, a, x0=1.0, R=1, average=False):
    """Renvoie un tableau (n_iter + 1, R) : les itérés x_n de R trajectoires.

    Pas : gamma_n = C / (n + 1)^a.
    Si average=True, renvoie aussi la moyenne de Polyak-Ruppert
    bar_x_n = (x_0 + ... + x_n) / (n + 1).
    """
    xs = np.empty((n_iter + 1, R))
    xs[0] = x0
    xk = np.full(R, x0, dtype=float)
    for n in range(n_iter):
        y = rng.gamma(SHAPE, size=R)              # une nouvelle observation par trajectoire
        step = C / (n + 1) ** a
        xk = xk - step * ((y < xk) - 0.5)         # (y < xk) vaut 1 ou 0 : c'est 1{Y < x_n}
        xs[n + 1] = xk
    if average:
        bar = np.cumsum(xs, axis=0) / np.arange(1, n_iter + 2)[:, None]
        return xs, bar
    return xs


# Une trajectoire avec le pas classique gamma_n = 2 / n.
I = 10_000
traj = robbins_monro(I, C=2, a=1.0)[:, 0]

plt.figure(figsize=(7, 3.5))
plt.plot(traj, lw=0.8, label="x_n")
plt.axhline(MEDIAN, color="tab:orange", label="vraie médiane")
plt.ylim(1.0, 2.2)
plt.xlabel("n")
plt.title("Robbins-Monro, pas C / n avec C = 2")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "rm_trajectoire.png", dpi=150)
plt.close()
print(f"médiane exacte {MEDIAN:.4f} | estimation après {I} itérations : {traj[-1]:.4f}")


# ----------------------------------------------------------------------------
# 3. Vitesse de convergence : erreur quadratique moyenne sur R = 300 trajectoires
# ----------------------------------------------------------------------------
# Théorie (pas C / n^a) :
#   * 1/2 < a < 1           : E|x_n - m|^2 ~ n^(-a) ;
#   * a = 1 et C f(m) > 1/2 : E|x_n - m|^2 ~ 1/n, la vitesse optimale ;
#   * a = 1 et C f(m) < 1/2 : E|x_n - m|^2 ~ n^(-2 C f(m)), beaucoup plus lent ;
#   * moyennisation de Polyak-Ruppert : ~ 1/n quel que soit a dans ]1/2, 1[,
#     sans avoir à connaître f(m).
# Ici f(m) = 0.313 : C = 2 vérifie la condition (C f(m) = 0.63), C = 0.5 non (0.16).
n_iter, R = 100_000, 300
configs = {
    "a = 0.6, C = 2": dict(C=2, a=0.6),
    "a = 1, C = 2 (C f(m) > 1/2)": dict(C=2, a=1.0),
    "a = 1, C = 0.5 (C f(m) < 1/2)": dict(C=0.5, a=1.0),
}

ns = np.unique(np.logspace(1, np.log10(n_iter), 60).astype(int))
mse = {}
for name, p in configs.items():
    xs, bar = robbins_monro(n_iter, R=R, average=True, **p)
    mse[name] = ((xs[ns] - MEDIAN) ** 2).mean(axis=1)
    if p["a"] == 0.6:
        mse["a = 0.6, C = 2, moyennisé"] = ((bar[ns] - MEDIAN) ** 2).mean(axis=1)

plt.figure(figsize=(7, 4.5))
print("\npente de log(EQM) en fonction de log(n), sur n >= 1000 :")
for name, err in mse.items():
    keep = ns >= 1000
    slope = np.polyfit(np.log(ns[keep]), np.log(err[keep]), 1)[0]
    print(f"  {name:35s} pente = {slope:5.2f}")
    plt.loglog(ns, err, label=f"{name} (pente {slope:.2f})")
plt.loglog(ns, 0.25 / F_M**2 / ns, "k--", lw=1,
           label="borne optimale 1 / (4 f(m)² n)")
plt.xlabel("n")
plt.ylabel("erreur quadratique moyenne")
plt.title("Vitesse de convergence (300 trajectoires)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "rm_vitesse.png", dpi=150)
plt.close()
