"""
analyse_quiz.py  -  Est-ce que mon oeil (les cas pris dans le quiz) fait mieux que le hasard ?

Lit resultats/reponses_quiz.txt (la ligne "Quiz SMC : id=O/N ..." exportee par quiz_smc.html)
et setups_smc.json (produit par smc_reperage.py). Ne passe aucun ordre.

REGLE FIXEE AVANT DE CONCLURE : on s'arrete a 300 cas juges et au moins 25 cas pris.
L'oeil est juge bon seulement si au moins 45 % des cas pris gagnent ET si un tirage au hasard de meme taille
fait aussi bien dans moins de 5 % des cas.

Usage :  python analyse_quiz.py [fichier_reponses] [coupures]
         coupures = envois successifs separes par des virgules (defaut : 137,209).
"""
import json
import re
import sys
from math import comb
from pathlib import Path

DOSSIER = Path(__file__).parent
SEUIL_JUGES, SEUIL_PRIS, SEUIL_GAGNANTS, SEUIL_P = 300, 25, 0.45, 0.05


def proba_hasard(N, W, n, w):
    """Chance qu'un tirage au hasard de n cas parmi N (dont W gagnants) en ait au moins w gagnants."""
    return sum(comb(W, k) * comb(N - W, n - k) for k in range(w, min(n, W) + 1)) / comb(N, n)


def ligne(titre, lot, setups):
    N = len(lot)
    tous = [setups[i]["R"] for i, _ in lot]
    pris = [setups[i]["R"] for i, r in lot if r == "O"]
    ref = [setups[i]["R"] for i, r in lot if r == "N"]
    W, n, w = sum(x > 0 for x in tous), len(pris), sum(x > 0 for x in pris)
    p = proba_hasard(N, W, n, w) if n else float("nan")
    print(f"{titre:14s} juges {N:4d} (base {W / N * 100:4.1f} %) | pris {n:3d}: {w:2d} gagnants "
          f"({w / max(n, 1) * 100:3.0f} %), R/cas {sum(pris) / max(n, 1):+.2f} | "
          f"refuses {len(ref):4d}: {sum(x > 0 for x in ref) / max(len(ref), 1) * 100:4.1f} %, "
          f"R/cas {sum(ref) / max(len(ref), 1):+.2f} | hasard fait aussi bien : {p * 100:4.1f} %")
    return N, n, w, p


def main():
    fichier = Path(sys.argv[1]) if len(sys.argv) > 1 else DOSSIER / "resultats" / "reponses_quiz.txt"
    coupures = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [137, 209]
    setups = {x["id"]: x for x in json.loads((DOSSIER / "setups_smc.json").read_text(encoding="utf-8"))}
    rep = re.findall(r"([MH]\d+-\d{8}-\d{4}-[AV])=([ON])", fichier.read_text(encoding="utf-8"))
    inconnus = [i for i, _ in rep if i not in setups]
    if inconnus:
        raise SystemExit(f"{len(inconnus)} cas du quiz absents de setups_smc.json : relance smc_reperage.py "
                         f"avec les memes donnees que celles du quiz.")
    bornes = [0] + [c for c in coupures if c < len(rep)] + [len(rep)]
    for a, b in zip(bornes, bornes[1:]):
        ligne(f"cas {a + 1}-{b}", rep[a:b], setups)
    print()
    N, n, w, p = ligne("TOUT", rep, setups)
    print("\n" + "=" * 60)
    if N < SEUIL_JUGES or n < SEUIL_PRIS:
        print(f"PAS ASSEZ DE CAS ({N} juges, {n} pris) : il en faut {SEUIL_JUGES} et {SEUIL_PRIS}.")
    elif w / n >= SEUIL_GAGNANTS and p < SEUIL_P:
        print("DEMONTRE : les cas pris font mieux que le hasard (a confirmer sur de nouveaux cas).")
    else:
        print("NON DEMONTRE : les cas pris ne font pas mieux que le hasard.")
    print("=" * 60)


if __name__ == "__main__":
    main()
