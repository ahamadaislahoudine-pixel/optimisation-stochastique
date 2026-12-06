"""
Recuit simulé pour le problème du voyageur de commerce (N = 50 villes).

On cherche l'ordre de visite sigma (une permutation des villes) qui minimise
la longueur U(sigma) du chemin. Il y a 50! ordres possibles : impossible de
tous les essayer.

Recuit simulé : on se promène dans l'ensemble des permutations.
  * mouvement proposé : on choisit deux positions i < j au hasard et on
    retourne le morceau de chemin entre elles (mouvement "2-opt") ;
  * on l'accepte avec probabilité exp(-beta_n * max(U(nouveau) - U(ancien), 0)) :
    toujours si le chemin raccourcit, parfois s'il s'allonge ;
  * beta_n (l'inverse de la température) augmente lentement, en log(n) :
    au début on accepte beaucoup de détériorations pour sortir des minima
    locaux, à la fin on n'accepte presque plus que des améliorations.

Avec beta_n = log(n) / c et c assez grand, la chaîne se concentre sur les
minima globaux (théorème de convergence du recuit simulé).

Le script compare trois réglages de la température et une descente pure
(beta infini : on n'accepte que les améliorations).
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

N = 50
I = 200_000                       # nombre d'itérations : largement de quoi converger

# Les villes : N points uniformes dans le carré [0, 1]^2, toujours les mêmes (graine fixée).
city_rng = np.random.default_rng(42)
pts = city_rng.uniform(0, 1, size=(N, 2))


def U(sigma):
    """Longueur du chemin qui visite les villes dans l'ordre sigma (chemin ouvert)."""
    p = pts[sigma]
    return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


def explor(sig, rng):
    """Mouvement 2-opt : retourne le segment sig[i..j] (i < j tirés au hasard).

    Pour k = 0, ..., j - i, la position i + k reçoit l'ancienne ville j - k :
    c'est exactement sig[i:j+1] lu à l'envers.
    """
    i, j = sorted(rng.choice(N, size=2, replace=False))
    sigp = sig.copy()
    sigp[i:j + 1] = sig[i:j + 1][::-1]
    return sigp


def recuit(C_beta, n_iter=I, seed=0):
    """Recuit simulé avec beta_n = C_beta * log(n + e) / N.

    C_beta = np.inf donne une descente pure : seules les améliorations sont acceptées.
    Renvoie le meilleur ordre trouvé et l'historique des longueurs.
    """
    rng = np.random.default_rng(seed)
    sigma = np.arange(N)                   # ordre initial : 0, 1, ..., N-1 (chemin au hasard)
    u1 = U(sigma)
    hist = np.empty(n_iter + 1)
    hist[0] = u1
    best, best_u = sigma.copy(), u1
    for n in range(n_iter):
        ssig = explor(sigma, rng)
        u2 = U(ssig)
        diff = u2 - u1
        if diff <= 0:
            accept = True                  # amélioration : toujours acceptée
        elif np.isinf(C_beta):
            accept = False                 # descente pure
        else:
            beta = C_beta * np.log(n + np.e) / N
            accept = rng.random() < np.exp(-beta * diff)
        if accept:
            sigma, u1 = ssig, u2
            if u1 < best_u:
                best, best_u = sigma.copy(), u1
        hist[n + 1] = u1
    return best, hist


def count_crossings(sigma):
    """Nombre de paires d'arêtes non consécutives qui se croisent."""
    p = pts[sigma]
    seg = [(p[k], p[k + 1]) for k in range(N - 1)]

    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    def cross(s, t):
        (a, b), (c, d) = s, t
        return ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d)

    return sum(cross(seg[k], seg[l]) for k in range(N - 1) for l in range(k + 2, N - 1))


if __name__ == "__main__":
    # Réglages comparés. Un mouvement typique change la longueur de 0.1 à 1 :
    #   C_beta = 50   : beta va de 1 à 12  -> trop chaud, la chaîne erre jusqu'au bout ;
    #   C_beta = 300  : beta va de 6 à 73  -> bon compromis ;
    #   C_beta = 3000 : beta va de 60 à 730 -> presque une descente dès le départ.
    settings = {"C_beta = 50": 50, "C_beta = 300": 300,
                "C_beta = 3000": 3000, "descente pure": np.inf}

    results = {}
    for name, cb in settings.items():
        # Trois lancers indépendants par réglage, pour ne pas conclure sur un coup de chance.
        runs = [recuit(cb, seed=s) for s in range(3)]
        lengths = [U(b) for b, _ in runs]
        best_run = runs[int(np.argmin(lengths))]
        results[name] = (best_run, lengths)
        print(f"{name:15s} longueurs finales : "
              + ", ".join(f"{l:.3f}" for l in lengths)
              + f"   | croisements du meilleur : {count_crossings(best_run[0])}")

    # Évolution de la longueur au fil des itérations (meilleur des 3 lancers).
    plt.figure(figsize=(7, 4))
    for name, ((_, hist), _) in results.items():
        plt.plot(hist, lw=0.8, label=name)
    plt.xscale("log")
    plt.xlabel("itération n")
    plt.ylabel("longueur U(sigma_n)")
    plt.title("Recuit simulé : longueur du chemin au fil des itérations")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "recuit_energie.png", dpi=150)
    plt.close()

    # Chemin initial et meilleur chemin trouvé.
    best_name = min(results, key=lambda k: min(results[k][1]))
    best_sigma = results[best_name][0][0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, sig, title in [(axes[0], np.arange(N), f"chemin initial, U = {U(np.arange(N)):.2f}"),
                           (axes[1], best_sigma, f"après recuit ({best_name}), U = {U(best_sigma):.2f}")]:
        p = pts[sig]
        ax.plot(p[:, 0], p[:, 1], "-", color="tab:pink", lw=1.2)
        ax.plot(pts[:, 0], pts[:, 1], "o", color="tab:blue", ms=4)
        ax.plot(*p[0], "s", color="tab:green", ms=7, label="départ")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG / "recuit_chemins.png", dpi=150)
    plt.close()
