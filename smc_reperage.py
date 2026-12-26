"""Repère TOUS les setups du schéma sur l'or, dans le passé. Ne passe aucun ordre.

Le schéma (conditions volontairement minimales) :
  1. Order block : la dernière bougie baissière avant une poussée haussière (zone = de son plus bas à son plus haut).
  2. Grosse poussée : dans les 10 bougies suivantes, le prix CLÔTURE à au moins 3 fois une bougie moyenne
     (ATR) au-dessus de la zone, sans jamais clôturer sous la zone. Une mèche isolée ne compte pas.
  3. Le prix redescend (au moins 2 bougies après le sommet) et revient dans la zone.
  4. Une bougie vient mécher dans la zone : mèche basse plus longue que le corps, clôture au-dessus de la zone.
     On a 4 bougies après le premier retour pour la trouver ; une clôture sous la zone annule le setup.
Les ventes sont le même schéma à l'envers (bougie haussière, grosse chute, retour par en dessous).

Le trade : entrée à la clôture de la bougie à mèche, stop sous la zone (0,2 ATR de marge), objectif 2 fois le risque,
spread compris. On saute les setups dont le risque est inférieur à 0,4 ATR (le spread les mangerait).
Les réglages sont en haut du fichier : modifiables, puis relancer le programme pour voir plus ou moins de setups.

Lit donnees3_M5/M15/M30/H1.csv (ou donnees_*.csv) dans ce dossier. Écrit setups_smc.csv (le tableau) et
setups_smc.json (avec les bougies, pour smc_quiz.py).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DOSSIER = Path(__file__).parent
ECHELLES = {"M5": 5, "M15": 15, "M30": 30, "H1": 60}
DECALAGE_SERVEUR = pd.Timedelta("1h")        # heure du courtier moins heure de Paris

# Réglages
FENETRE_POUSSEE = 10      # la poussée doit se faire dans ces bougies
POUSSEE_ATR = 3.0         # hauteur de la poussée au-dessus de la zone, en bougies moyennes
AGE_MAX = 150             # le retour doit venir dans ces bougies
RETOUR_MIN = 2            # bougies entre le sommet et le retour
ESSAIS = 4                # bougies pour trouver la mèche après le premier retour
MECHE_CORPS = 1.0         # mèche basse au moins aussi longue que le corps
MARGE_STOP_ATR = 0.2
RISQUE_MIN_ATR = 0.4
RR = 2.0
ATR_N = 14
DOUBLON_MIN = 120         # même sens à moins de 2 h : un seul garde (le même mouvement vu sur deux unités)
BOUGIES_AVANT, BOUGIES_APRES = 175, 80      # assez pour toujours voir l'order block, même un vieux


def lire(ech):
    for nom in (f"donnees3_{ech}.csv", f"donnees_{ech}.csv"):
        f = DOSSIER / nom
        if f.exists():
            df = pd.read_csv(f, parse_dates=["date"])
            return df.drop_duplicates("date").sort_values("date").reset_index(drop=True), nom
    return None, None


def atr(df):
    h, l, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).rolling(ATR_N).mean().shift(1).to_numpy()      # sans la bougie en cours


def chercher(o, h, l, c, a):
    """Setups d'achat : (k, sommet, retour, mèche, haut, bas). Les ventes passent par un miroir des prix."""
    n, trouves = len(o), []
    for k in range(30, n - FENETRE_POUSSEE - 3):
        if not (c[k] < o[k] and c[k + 1] >= o[k + 1]) or np.isnan(a[k]):
            continue
        haut, bas = h[k], l[k]
        fin = k + FENETRE_POUSSEE
        m = k + 1 + int(np.argmax(c[k + 1:fin + 1]))        # la poussée se mesure aux clôtures : une mèche isolée n'en est pas une
        if c[m] - haut < POUSSEE_ATR * a[k] or (c[k + 1:m + 1] < bas).any():
            continue
        r = next((j for j in range(m + RETOUR_MIN, min(k + AGE_MAX, n - 1)) if l[j] <= haut), None)
        if r is None:
            continue
        for e in range(r, min(r + ESSAIS, n - 1)):
            if c[e] < bas:
                break
            corps, meche = abs(c[e] - o[e]), min(o[e], c[e]) - l[e]
            if l[e] <= haut < c[e] and h[e] > l[e] and meche >= MECHE_CORPS * corps:
                trouves.append((k, m, r, e, haut, bas))
                break
    return trouves


def issue(df, sens, e, haut, bas, a):
    """Entrée, stop, objectif et résultat (+RR ou -1), spread compris. None si le trade n'est pas résolu."""
    h, l, c, cout = (df[x].to_numpy() for x in ("high", "low", "close", "cout"))
    marge = MARGE_STOP_ATR * a[e]
    if sens == 1:
        entree, stop = c[e] + cout[e], bas - marge
    else:
        entree, stop = c[e], haut + marge
    risque = abs(entree - stop)
    if np.isnan(a[e]) or risque < RISQUE_MIN_ATR * a[e]:
        return None
    objectif = entree + sens * RR * risque
    for t in range(e + 1, len(df)):
        if sens == 1:
            if l[t] <= stop:
                return entree, stop, objectif, -1.0, t
            if h[t] >= objectif:
                return entree, stop, objectif, RR, t
        else:
            if h[t] + cout[t] >= stop:
                return entree, stop, objectif, -1.0, t
            if l[t] + cout[t] <= objectif:
                return entree, stop, objectif, RR, t
    return None


def reperer():
    cas = []
    for ech, minutes in ECHELLES.items():
        df, nom = lire(ech)
        if df is None:
            print(f"{ech} : pas de fichier de données, ignoré.")
            continue
        o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
        a = atr(df)
        avant = len(cas)
        for sens in (1, -1):
            miroir = (o, h, l, c) if sens == 1 else (-o, -l, -h, -c)
            for k, m, r, e, haut, bas in chercher(*miroir, a):
                if sens == -1:
                    haut, bas = -bas, -haut                     # retour aux vrais prix
                res = issue(df, sens, e, haut, bas, a)
                if res is None:
                    continue
                entree, stop, objectif, R, fin = res
                debut, bout = max(e - BOUGIES_AVANT + 1, 0), min(e + BOUGIES_APRES + 1, len(df))
                base = round(float(bas), 2)
                cas.append({
                    "id": f"{ech}-{df.date.iloc[e]:%Y%m%d-%H%M}-{'A' if sens == 1 else 'V'}",
                    "tf": ech, "sens": "achat" if sens == 1 else "vente",
                    "date": (df.date.iloc[e] - DECALAGE_SERVEUR).strftime("%Y-%m-%d %H:%M"),
                    "R": R, "risque": round(float(abs(entree - stop)), 2),
                    "poussee_atr": round(float(((c[m] - l[k]) if sens == 1 else (h[k] - c[m])) / a[k]), 1),
                    "duree": int(fin - e),
                    "base": base, "zone": [round(float(haut) - base, 2), 0.0],
                    "k": max(k - debut, 0), "coupe": e - debut,
                    "entree": round(float(entree) - base, 2), "stop": round(float(stop) - base, 2),
                    "objectif": round(float(objectif) - base, 2), "fin": min(fin - debut, bout - 1 - debut),
                    "bougies": [[round(float(v) - base, 2) for v in x]
                                for x in zip(o[debut:bout], h[debut:bout], l[debut:bout], c[debut:bout])]})
        print(f"{ech} ({nom}) : {len(cas) - avant} setups, du {df.date.iloc[0]:%d/%m/%Y} au {df.date.iloc[-1]:%d/%m/%Y}")
    return sorted(cas, key=lambda x: x["date"])


def sans_doublons(cas):
    garde = []
    for x in cas:
        t = pd.Timestamp(x["date"])
        if not any(x["sens"] == y["sens"] and abs((t - pd.Timestamp(y["date"])).total_seconds()) < DOUBLON_MIN * 60
                   for y in garde[-40:]):
            garde.append(x)
    return garde


def bilan(cas):
    lignes = []
    for titre, filtre in (("Tous", lambda x: True), ("Achats", lambda x: x["sens"] == "achat"),
                          ("Ventes", lambda x: x["sens"] == "vente"),
                          *((e, (lambda e: lambda x: x["tf"] == e)(e)) for e in ECHELLES)):
        s = [x for x in cas if filtre(x)]
        if s:
            p = sum(x["R"] > 0 for x in s) / len(s)
            lignes.append(f"  {titre:8} {len(s):5} setups, {p:5.1%} gagnants (± {2 * (p * (1 - p) / len(s)) ** 0.5:.0%}),"
                          f" {sum(x['R'] for x in s) / len(s):+.2f} R par trade")
    return lignes


def main():
    cas = reperer()
    if not cas:
        raise SystemExit("Aucun setup : vérifie que les fichiers donnees3_*.csv sont dans ce dossier.")
    brut = len(cas)
    cas = sans_doublons(cas)
    print(f"\n{brut} setups, {len(cas)} après avoir retiré le même mouvement vu deux fois.")
    print(f"Avec un objectif de {RR:.0f} fois le risque, il faut {1 / (1 + RR):.1%} de gagnants pour ne rien perdre.")
    print("\n".join(bilan(cas)))
    (DOSSIER / "setups_smc.json").write_text(json.dumps(cas), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in x.items() if k not in ("bougies", "zone", "k", "coupe", "base", "entree",
                                                          "stop", "objectif", "fin")} for x in cas]
                 ).to_csv(DOSSIER / "setups_smc.csv", index=False, sep=";", encoding="utf-8-sig")
    print("\nÉcrit : setups_smc.csv (le tableau) et setups_smc.json (pour smc_quiz.py).")


if __name__ == "__main__":
    main()
