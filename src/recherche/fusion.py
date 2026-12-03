"""Reciprocal Rank Fusion (Cormack, Clarke et Büttcher, SIGIR 2009), pondérée.

score(d) = Σ_listes  poids_liste / (k + rang_liste(d))      rang à partir de 1, k = 60 par défaut

La fusion ne s'appuie que sur les rangs : elle combine des scores de natures différentes (cosinus dense, produit
scalaire lexical, cosinus CLIP) sans avoir à les étalonner. Elle est faite ici, en Python, plutôt que dans Qdrant :
on garde ainsi le rang de chaque élément dans chaque liste, utile pour expliquer un résultat et analyser un échec.
"""
from __future__ import annotations


def rrf(listes: dict[str, list[str]], k: int = 60, poids: dict[str, float] | None = None) -> list[tuple[str, float, dict[str, int]]]:
    """listes : {nom: [uid classés du meilleur au moins bon]}. Renvoie [(uid, score, {nom: rang})] trié."""
    poids = poids or {}
    scores: dict[str, float] = {}
    rangs: dict[str, dict[str, int]] = {}
    for nom, uids in listes.items():
        w = poids.get(nom, 1.0)
        if w <= 0:
            continue
        vus = set()
        for rang, uid in enumerate(uids, start=1):
            if uid in vus:
                continue
            vus.add(uid)
            scores[uid] = scores.get(uid, 0.0) + w / (k + rang)
            rangs.setdefault(uid, {})[nom] = rang
    ordre = sorted(scores, key=lambda u: (-scores[u], min(rangs[u].values()), u))
    return [(u, scores[u], rangs[u]) for u in ordre]
