"""Stratégie « volume profile » sur l'or : bot de détection + backtest. Ne passe aucun ordre.

RÈGLES (fixées avant de voir le moindre résultat, jamais retouchées ensuite) :
  Niveaux : POC, VAH, VAL (zone de valeur à 70 %) du profil de la VEILLE (jour de Paris précédent),
            figés pour toute la journée. Volume = tick volume des bougies, réparti sur leur hauteur.
  Signal A, « mèche sur le POC » : depuis au moins 6 h, le prix était du même côté du POC (aucune clôture de
            l'autre côté). La bougie touche le POC avec une mèche d'au moins 50 % de sa hauteur et clôture du côté
            d'où le prix vient. Au-dessus : achat. En dessous : vente.
  Signal B, « cassure puis retest » : dans les 6 dernières heures, le prix a clôturé de l'autre côté du POC (cassure),
            n'est pas revenu clôturer de l'ancien côté, puis une bougie touche le POC avec la même mèche de rejet et clôture
            du côté de la cassure. Cassure par le bas, retest rejeté : vente. Cassure par le haut : achat.
  Trade   : entrée à la clôture de la bougie signal, stop au-delà de la mèche (+ 0,1 ATR), objectif 2 fois le risque,
            sortie forcée après 24 h. Un seul trade à la fois. Spread compris. On saute si le risque < 0,3 ATR.
  Contrôle : on refait la même chose avec un faux niveau (prix tiré au hasard dans la fourchette de la veille),
            40 fois. Si le vrai POC ne fait pas mieux que ces faux niveaux, le volume n'apporte rien.
  VERDICT « DÉMONTRÉ » seulement si : au moins 60 trades, R par trade positif même au bas de la marge d'erreur (2 écarts-types),
            positif sur chaque moitié de la période, et meilleur que 90 % des faux niveaux. Sinon « NON DÉMONTRÉ ».

Lit donnees3_M15.csv (3 ans) et donnees3_M5.csv (créés par test_sessions.py). Écrit resultats_volume_profile.txt.
Ce n'est pas un conseil d'investissement.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DOSSIER = Path(__file__).parent
DECALAGE_SERVEUR = pd.Timedelta("1h")        # heure du courtier moins heure de Paris
RR, MECHE, MARGE_ATR, RISQUE_MIN_ATR, ATR_N = 2.0, 0.5, 0.1, 0.3, 14
RETOUR_MIN, DUREE_MAX_MIN, ZONE_VALEUR, BIN = 360, 1440, 0.70, 1.0
REPETITIONS = 40


def profil_veille(df):
    """POC, VAH, VAL de chaque jour de Paris, calculés avec la journée précédente."""
    paris = df.date - DECALAGE_SERVEUR
    jour = paris.dt.normalize()
    h, l, v = df.high.to_numpy(), df.low.to_numpy(), df.tick_volume.to_numpy().astype(float)
    niveaux, bornes = {}, {}
    for j, idx in df.groupby(jour).indices.items():
        bas, haut = np.floor(l[idx].min()), np.ceil(h[idx].max())
        n = max(int(round((haut - bas) / BIN)), 1)
        vol = np.zeros(n)
        for i in idx:
            a = int((l[i] - bas) // BIN)
            b = max(a, min(int((h[i] - bas - 1e-9) // BIN), n - 1))
            vol[a:b + 1] += v[i] / (b - a + 1)
        if vol.sum() <= 0:
            continue
        max_ = np.flatnonzero(vol == vol.max())
        poc = int(max_[np.argmin(abs(max_ - n / 2))])
        a = b = poc
        total = vol[poc]
        while total < ZONE_VALEUR * vol.sum() and (a > 0 or b < n - 1):
            haut2 = vol[b + 1:b + 3].sum() if b < n - 1 else -1
            bas2 = vol[max(a - 2, 0):a].sum() if a > 0 else -1
            if haut2 >= bas2:
                total += vol[b + 1:b + 3].sum()
                b = min(b + 2, n - 1)
            else:
                total += vol[max(a - 2, 0):a].sum()
                a = max(a - 2, 0)
        niveaux[j] = (bas + (poc + .5) * BIN, bas + (b + 1) * BIN, bas + a * BIN)
        bornes[j] = (l[idx].min(), h[idx].max())
    # une « veille » doit être une vraie séance (pas le dimanche soir, qui ne dure qu'une heure)
    nb = {j: len(idx) for j, idx in df.groupby(jour).indices.items()}
    seuil = 0.5 * float(np.median(list(nb.values())))
    suivant, derniere = {}, None
    for j in sorted(nb):
        if derniere is not None:
            suivant[j] = derniere
        if j in niveaux and nb[j] >= seuil:
            derniere = j
    return jour, suivant, niveaux, bornes


def tableau(df, suivant, niveaux, bornes, aleatoire=None):
    """Niveaux de la veille alignés sur chaque bougie (NaN si pas de veille). aleatoire : graine d'un faux niveau."""
    jour = (df.date - DECALAGE_SERVEUR).dt.normalize()
    rng = None if aleatoire is None else np.random.default_rng(aleatoire)
    cache, sortie = {}, np.full((len(df), 3), np.nan)
    for i, j in enumerate(jour):
        if j not in suivant:
            continue
        if j not in cache:
            veille = suivant[j]
            poc, vah, val = niveaux[veille]
            if rng is not None:
                poc = rng.uniform(*bornes[veille])
            cache[j] = (poc, vah, val)
        sortie[i] = cache[j]
    return sortie


def signaux(df, niv, minutes):
    """Pour chaque bougie : +1 achat, -1 vente, 0 rien, séparément pour A et B (le bot de détection)."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    L = niv[:, 0]
    n, fen = len(df), max(int(RETOUR_MIN / minutes), 2)
    hauteur = h - l
    ok = hauteur > 0
    m_bas = np.where(ok, (np.minimum(o, c) - l) / np.where(ok, hauteur, 1), 0)    # mèche basse
    m_haut = np.where(ok, (h - np.maximum(o, c)) / np.where(ok, hauteur, 1), 0)   # mèche haute
    achat_touche = ok & (l <= L) & (c > L) & (m_bas >= MECHE)
    vente_touche = ok & (h >= L) & (c < L) & (m_haut >= MECHE)
    dessus_tout = np.ones(n, bool)       # toutes les clôtures des 6 dernières heures au-dessus
    dessous_tout = np.ones(n, bool)
    recent_autre_haut = np.full(n, fen + 1)    # plus petit k tel que la clôture k bougies avant est <= L
    recent_autre_bas = np.full(n, fen + 1)     # plus petit k tel que la clôture k bougies avant est >= L
    for k in range(1, fen + 1):
        ck = np.full(n, np.nan)
        ck[k:] = c[:-k]
        with np.errstate(invalid="ignore"):
            au_dessus, au_dessous = ck > L, ck < L
            dessus_tout &= au_dessus
            dessous_tout &= au_dessous
            recent_autre_haut = np.where((ck <= L) & (recent_autre_haut > k), k, recent_autre_haut)
            recent_autre_bas = np.where((ck >= L) & (recent_autre_bas > k), k, recent_autre_bas)
    A = np.where(achat_touche & dessus_tout, 1, np.where(vente_touche & dessous_tout, -1, 0))
    # B : cassure dans la fenêtre, le prix reste du côté de la cassure jusqu'au retest rejeté
    B = np.where(achat_touche & (recent_autre_haut >= 2) & (recent_autre_haut <= fen), 1,
                 np.where(vente_touche & (recent_autre_bas >= 2) & (recent_autre_bas <= fen), -1, 0))
    valide = ~np.isnan(L)
    return A * valide, B * valide


def atr(df):
    h, l, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).rolling(ATR_N).mean().shift(1).to_numpy()      # sans la bougie en cours


def backtest(df, sig, minutes):
    """Un trade à la fois. Retourne un DataFrame (date, sens, R)."""
    o, h, l, c, cout = (df[k].to_numpy() for k in ("open", "high", "low", "close", "cout"))
    a, n, duree = atr(df), len(df), int(DUREE_MAX_MIN / minutes)
    res, libre = [], 0
    for i in np.flatnonzero(sig != 0):
        if i < libre or np.isnan(a[i]) or i + 1 >= n:
            continue
        s = sig[i]
        marge = MARGE_ATR * a[i]
        if s == 1:
            entree, stop = c[i] + cout[i], l[i] - marge
        else:
            entree, stop = c[i], h[i] + marge
        risque = abs(entree - stop)
        if risque < RISQUE_MIN_ATR * a[i]:
            continue
        objectif = entree + s * RR * risque
        R, sortie = None, min(i + duree, n - 1)
        for t in range(i + 1, sortie + 1):
            if s == 1:
                if l[t] <= stop: R = -1.0; break
                if h[t] >= objectif: R = RR; break
            else:
                if h[t] + cout[t] >= stop: R = -1.0; break
                if l[t] + cout[t] <= objectif: R = RR; break
        if R is None:
            prix = c[sortie] if s == 1 else c[sortie] + cout[sortie]
            R, t = s * (prix - entree) / risque, sortie
        res.append((df.date.iloc[i] - DECALAGE_SERVEUR, s, R))
        libre = t + 1
    return pd.DataFrame(res, columns=["date", "sens", "R"])


def ligne(nom, x):
    n = len(x)
    if n == 0:
        return f"  {nom:34} 0 trade"
    p = (x.R > 0).mean()
    return (f"  {nom:34} {n:4} trades  {p:5.1%} gagnants (± {2 * (p * (1 - p) / n) ** 0.5:.0%})"
            f"  {x.R.mean():+.2f} R/trade  total {x.R.sum():+.0f} R")


def etude(df, minutes, nom):
    jour, suivant, niveaux, bornes = profil_veille(df)
    niv = tableau(df, suivant, niveaux, bornes)
    A, B = signaux(df, niv, minutes)
    essais = {"A mèche sur le POC": A, "B cassure puis retest": B}
    # A et B ne se recouvrent pas ; ensemble, le premier signal libre est pris
    essais["A + B ensemble"] = np.where(A != 0, A, B)
    L = [f"{nom} : {len(df)} bougies, du {df.date.iloc[0]:%d/%m/%Y} au {df.date.iloc[-1]:%d/%m/%Y}", ""]
    resultats = {}
    for titre, sig in essais.items():
        r = backtest(df, sig, minutes)
        resultats[titre] = r
        L.append(ligne(titre, r))
    r = resultats["A + B ensemble"]
    if len(r):
        milieu = r.date.iloc[0] + (r.date.iloc[-1] - r.date.iloc[0]) / 2
        L += ["", "A + B ensemble, par moitié et par année :", ligne("  1re moitié", r[r.date < milieu]),
              ligne("  2e moitié", r[r.date >= milieu])]
        for an, g in r.groupby(r.date.dt.year):
            L.append(ligne(f"  {an}", g))
        h = r.date.dt.hour + r.date.dt.minute / 60
        L += ["", "Par heure de Paris (à titre indicatif, beaucoup de comparaisons) :",
              ligne("  Asie 0h-6h", r[h < 6]), ligne("  15h30-18h30", r[(h >= 15.5) & (h < 18.5)])]
        # faux niveaux
        moyennes, nb = [], []
        for graine in range(REPETITIONS):
            nivf = tableau(df, suivant, niveaux, bornes, aleatoire=graine)
            Af, Bf = signaux(df, nivf, minutes)
            rf = backtest(df, np.where(Af != 0, Af, Bf), minutes)
            if len(rf) >= 10:
                moyennes.append(rf.R.mean())
                nb.append(len(rf))
        if moyennes:
            moy = np.array(moyennes)
            rang = (moy < r.R.mean()).mean()
            L += ["", f"CONTRÔLE : {len(moy)} faux niveaux au hasard, {np.mean(nb):.0f} trades en moyenne :",
                  f"  R par trade des faux niveaux : moyenne {moy.mean():+.2f}, de {moy.min():+.2f} à {moy.max():+.2f}",
                  f"  le vrai POC fait mieux que {rang:.0%} d'entre eux"]
        else:
            rang = float("nan")
        n = len(r)
        marge = 2 * r.R.std() / n ** 0.5 if n > 1 else float("inf")
        moitie_ok = r[r.date < milieu].R.mean() > 0 and r[r.date >= milieu].R.mean() > 0 if n > 1 else False
        demontre = n >= 60 and r.R.mean() - marge > 0 and moitie_ok and rang >= 0.9
        L += ["", f"VERDICT {nom} : {'DÉMONTRÉ' if demontre else 'NON DÉMONTRÉ'}"
              f" (R par trade {r.R.mean():+.2f}, marge ± {marge:.2f}, les deux moitiés positives : {'oui' if moitie_ok else 'non'},"
              f" mieux que {rang:.0%} des faux niveaux)"]
    return L, (jour, suivant, niveaux)


def niveaux_du_jour(df, suivant, niveaux):
    """Les niveaux que le bot surveillerait aujourd'hui (la veille, figés)."""
    dernier = (df.date.iloc[-1] - DECALAGE_SERVEUR).normalize()
    veille = suivant.get(dernier)
    if veille is None:
        return "Pas de profil de la veille disponible."
    poc, vah, val = niveaux[veille]
    return (f"Niveaux de la veille ({veille:%d/%m}) pour le jour du {dernier:%d/%m} : "
            f"POC {poc:.1f}, VAH {vah:.1f}, VAL {val:.1f}. Dernier cours : {df.close.iloc[-1]:.1f}.")


def main():
    sorties = []
    for ech, minutes, nom in (("M15", 15, "M15 sur 3 ans"), ("M5", 5, "M5 (historique plus court)")):
        f = DOSSIER / f"donnees3_{ech}.csv"
        if not f.exists():
            sorties.append(f"{f.name} introuvable : lance d'abord test_sessions.py.")
            continue
        print(f"Étude {nom}...", flush=True)
        df = pd.read_csv(f, parse_dates=["date"])
        lignes, (jour, suivant, niveaux) = etude(df, minutes, nom)
        sorties += lignes + ["", niveaux_du_jour(df, suivant, niveaux), "", "=" * 60, ""]
    sorties.append("Le tick volume de MetaTrader n'est pas le vrai volume échangé : le profil est une approximation. "
                   "Avec peu de trades, un écart de la taille de la marge « ± » peut venir du seul hasard.")
    texte = "\n".join(sorties)
    (DOSSIER / "resultats_volume_profile.txt").write_text(texte, encoding="utf-8")
    print(texte)
    print("\nÉcrit dans resultats_volume_profile.txt")


if __name__ == "__main__":
    main()
