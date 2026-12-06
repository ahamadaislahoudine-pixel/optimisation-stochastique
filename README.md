# Optimisation stochastique : Robbins-Monro et recuit simulé

Deux algorithmes d'optimisation aléatoire, programmés en Python et testés numériquement :

1. **Robbins-Monro** : trouver le zéro d'une fonction que l'on ne connaît qu'à travers des observations bruitées. Application : estimer la médiane d'une loi Gamma(2) à partir de tirages.
2. **Recuit simulé** : chercher le minimum global d'une fonction sur un ensemble fini immense. Application : le problème du voyageur de commerce avec 50 villes.

Travail réalisé dans le cadre du cours *Advanced / Stochastic Optimization* (M2 Mathématiques, Université Côte d'Azur, 2026-2027).

## 1. Robbins-Monro : estimer une médiane

La médiane $m$ vérifie $F(m) = 1/2$. On ne connaît pas $F$, mais pour $Y \sim \text{Gamma}(2)$, $\mathbf{1}\lbrace Y < x\rbrace $ est un estimateur sans biais de $F(x)$. L'algorithme

$$x_{n+1} = x_n - \gamma_{n+1}\left(\mathbf{1}\lbrace Y_{n+1} < x_n\rbrace  - \tfrac12\right), \qquad \gamma_n = \frac{C}{n^a}$$

converge presque sûrement vers $m$ dès que $\sum \gamma_n = +\infty$ et $\sum \gamma_n^2 < +\infty$, c'est-à-dire $1/2 < a \le 1$.

![Trajectoire](figures/rm_trajectoire.png)

**Vitesse de convergence.** L'erreur quadratique moyenne est estimée sur 300 trajectoires indépendantes de $10^5$ itérations. Ici $f(m) \approx 0{,}313$ est la densité en la médiane.

| Pas | Pente théorique | Pente mesurée |
|---|---|---|
| $a = 0{,}6$, $C = 2$ | $-0{,}6$ | $-0{,}63$ |
| $a = 1$, $C = 2$ (donc $C f(m) = 0{,}63 > 1/2$) | $-1$ | $-0{,}99$ |
| $a = 1$, $C = 0{,}5$ (donc $C f(m) = 0{,}16 < 1/2$) | $-2Cf(m) = -0{,}31$ | $-0{,}33$ |
| $a = 0{,}6$ puis moyenne de Polyak-Ruppert | $-1$ | $-1{,}03$ |

![Vitesse de convergence](figures/rm_vitesse.png)

Ce qu'on retient :
- avec un pas en $C/n$, la vitesse optimale $1/n$ n'est atteinte que si $C f(m) > 1/2$. Avec $C$ trop petit, l'algorithme converge mais beaucoup plus lentement ;
- or $f(m)$ est inconnu en pratique. La **moyennisation de Polyak-Ruppert** règle le problème : avec un pas plus lent ($a = 0{,}6$), la moyenne des itérés atteint la vitesse $1/n$ et s'approche de la borne optimale $\frac{1}{4 f(m)^2 n}$, sans avoir besoin de connaître $f(m)$.

## 2. Recuit simulé : le voyageur de commerce

On cherche l'ordre de visite $\sigma$ de 50 villes qui minimise la longueur $U(\sigma)$ du chemin, parmi $50! \approx 3 \cdot 10^{64}$ ordres possibles.

À chaque itération, on retourne un morceau du chemin entre deux positions tirées au hasard (mouvement 2-opt). Le nouveau chemin est accepté avec probabilité

$$\exp\big(-\beta_n \max(U(\sigma') - U(\sigma), 0)\big), \qquad \beta_n = C_\beta \, \frac{\log(n + e)}{N}.$$

Un raccourci est donc toujours accepté, et un allongement l'est parfois. Cela permet de sortir des minima locaux tant que la température $1/\beta_n$ est élevée.

**Choix de la température** (200 000 itérations, 3 lancers par réglage) :

| Réglage | Longueurs finales | Commentaire |
|---|---|---|
| $C_\beta = 50$ | 6,32 ; 6,84 ; 6,75 | trop chaud : la chaîne erre encore à la fin |
| $C_\beta = 300$ | **5,20 ; 5,21 ; 5,20** | bon compromis, résultat quasi identique à chaque lancer |
| $C_\beta = 3000$ | 5,54 ; 5,69 ; 5,38 | refroidit trop vite, se bloque dans un minimum local |
| descente pure ($\beta = \infty$) | 5,53 ; 5,59 ; 5,43 | idem : n'accepte que les améliorations |

![Évolution de la longueur](figures/recuit_energie.png)

![Chemin initial et chemin optimisé](figures/recuit_chemins.png)

La descente pure descend le plus vite au début, mais s'arrête dans un minimum local. Le recuit bien réglé accepte quelques détériorations au début, puis termine 4 à 8 % plus bas, et retrouve le même chemin d'un lancer à l'autre.

**Pourquoi le chemin optimal n'a pas de croisement.** Si deux arêtes $[A, B]$ et $[C, D]$ du chemin se croisent, retourner le morceau entre $B$ et $C$ les remplace par $[A, C]$ et $[B, D]$. D'après l'inégalité triangulaire, appliquée dans les deux triangles formés autour du point de croisement, $|AC| + |BD| < |AB| + |CD|$ : le chemin raccourcit strictement. Un chemin avec un croisement n'est donc jamais optimal, et c'est exactement le mouvement proposé par l'algorithme qui permet de le supprimer. On le vérifie numériquement : 0 croisement pour les réglages qui convergent, 4 pour $C_\beta = 50$.

## Lancer le code

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python robbins_monro_mediane.py      # environ 10 secondes
python recuit_simule_voyageur.py     # environ 1 minute
```

Les figures sont enregistrées dans `figures/`. Les graines aléatoires sont fixées : les résultats sont reproductibles.

## Structure

```
.
├── robbins_monro_mediane.py     # algorithme, trajectoire, vitesses de convergence
├── recuit_simule_voyageur.py    # recuit simulé, comparaison des températures
├── figures/
└── requirements.txt
```
