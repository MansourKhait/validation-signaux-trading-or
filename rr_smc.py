"""
rr_smc.py  -  Et si on changeait l'objectif (le RR) ? Meme setups, meme entree, meme stop, objectifs differents.

Lit setups_smc.json et donnees3_M5/M15/M30/H1.csv dans ce dossier. Ne passe aucun ordre.

Pour chaque setup on rejoue le trade avec un objectif de 1, 1.5, 2, 3, 4 et 5 fois le risque, sur toute la
suite des donnees (pas seulement 80 bougies), spread compris, stop verifie avant l'objectif dans la meme bougie.

CRITERE FIXE AVANT DE LANCER :
  On regarde 3 choses : RR 3 seul, RR 4 seul, et le "panier" (1 trade a RR 2 + 1 a RR 3 + 1 a RR 4, meme stop).
  DEMONTRE seulement si, pour l'une d'elles, le R moyen par trade est positif ET que la borne basse de
  l'intervalle a 98,3 % (tirage de jours entiers, 4000 fois) est aussi au-dessus de 0.
  (98,3 % = 5 % partage entre 3 tests.)  Les autres RR (1, 1.5, 5, 2) sont donnes pour information, sans verdict.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from smc_reperage import lire, DECALAGE_SERVEUR

DOSSIER = Path(__file__).parent
RRS = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
PANIER = [2.0, 3.0, 4.0]
GRAINE = 5


def rejouer(df, sens, e, entree, stop, rrs):
    """Pour chaque RR : +RR, -1, ou None si ni stop ni objectif touche avant la fin des donnees."""
    h, l, cout = df.high.to_numpy(), df.low.to_numpy(), df.cout.to_numpy()
    risque = abs(entree - stop)
    cibles = {rr: entree + sens * rr * risque for rr in rrs}
    out = {rr: None for rr in rrs}
    restants = set(rrs)
    for t in range(e + 1, len(df)):
        if sens == 1:
            if l[t] <= stop:
                for rr in restants:
                    out[rr] = -1.0
                break
            for rr in list(restants):
                if h[t] >= cibles[rr]:
                    out[rr] = rr
                    restants.discard(rr)
        else:
            if h[t] + cout[t] >= stop:
                for rr in restants:
                    out[rr] = -1.0
                break
            for rr in list(restants):
                if l[t] + cout[t] <= cibles[rr]:
                    out[rr] = rr
                    restants.discard(rr)
        if not restants:
            break
    return out


def ic_jours(jours, valeurs, rng, n=4000, niveau=98.3):
    uj, inv = np.unique(jours, return_inverse=True)
    s = np.bincount(inv, weights=valeurs)
    c = np.bincount(inv)
    moy = []
    for _ in range(n):
        ch = rng.integers(0, len(uj), len(uj))
        moy.append(s[ch].sum() / c[ch].sum())
    b = (100 - niveau) / 2
    return np.percentile(moy, [b, 100 - b])


def main():
    rng = np.random.default_rng(GRAINE)
    setups = json.loads((DOSSIER / "setups_smc.json").read_text(encoding="utf-8"))
    dfs = {}
    for ech in ("M5", "M15", "M30", "H1"):
        df, _ = lire(ech)
        if df is not None:
            df["cle"] = df.date.dt.strftime("%Y%m%d-%H%M")
            dfs[ech] = (df, {k: i for i, k in enumerate(df["cle"])})
    lignes = []
    for x in setups:
        if x["tf"] not in dfs:
            continue
        df, idx = dfs[x["tf"]]
        cle = x["id"].split("-", 1)[1].rsplit("-", 1)[0]
        e = idx.get(cle)
        if e is None:
            continue
        sens = 1 if x["sens"] == "achat" else -1
        entree = df.close.iloc[e] + (df.cout.iloc[e] if sens == 1 else 0.0)
        stop = x["base"] + x["stop"]
        res = rejouer(df, sens, e, entree, stop, RRS)
        res["_jour"] = x["date"][:10]
        res["_R2_json"] = x["R"]
        lignes.append(res)
    t = pd.DataFrame(lignes)
    print(f"{len(t)} setups rejoues.")
    # controle : le RR 2 rejoue doit redonner le resultat de smc_reperage
    ok = t[2.0].notna()
    accord = (t.loc[ok, 2.0] == t.loc[ok, "_R2_json"]).mean()
    print(f"controle : le RR 2 rejoue redonne le meme resultat que smc_reperage dans {accord*100:.1f} % des cas")
    # on ne garde que les setups resolus pour TOUS les RR (sinon on compare des echantillons differents)
    tout = t[[rr for rr in RRS]].notna().all(axis=1)
    t = t[tout].reset_index(drop=True)
    print(f"{len(t)} setups resolus pour tous les objectifs ({tout.mean()*100:.1f} %)\n")

    jours = t["_jour"].values
    print("RR    gagnants  seuil   R moyen par trade   intervalle 98,3 %")
    for rr in RRS:
        v = t[rr].values
        gag = (v > 0).mean()
        lo, hi = ic_jours(jours, v, rng)
        print(f"{rr:<4}  {gag*100:6.1f} %  {100/(1+rr):5.1f} %   {v.mean():+.3f}            {lo:+.3f} a {hi:+.3f}")
    panier = t[PANIER].sum(axis=1).values / len(PANIER)   # R moyen par trade du panier
    lo, hi = ic_jours(jours, panier, rng)
    print(f"panier 2+3+4  -> {'':14s}{panier.mean():+.3f}            {lo:+.3f} a {hi:+.3f}   (par trade, 3 trades par setup)")

    verdict = []
    for nom, v in (("RR 3", t[3.0].values), ("RR 4", t[4.0].values), ("panier", panier)):
        lo, _ = ic_jours(jours, v, rng)
        verdict.append(v.mean() > 0 and lo > 0)
    print("\n" + "=" * 60)
    print("VERDICT : " + ("DEMONTRE sur ce test." if any(verdict) else
          "NON DEMONTRE. Aucun objectif (3, 4, panier) ne donne un resultat positif de facon fiable."))
    print("=" * 60)

    # par periode : le meilleur RR est-il stable ?
    print("\nR moyen par trade selon la periode (information) :")
    t["_annee"] = [d[:4] for d in jours]
    print(t.groupby("_annee")[[2.0, 3.0, 4.0]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
