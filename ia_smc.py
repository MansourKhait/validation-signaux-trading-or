"""
ia_smc.py  -  Une IA qui apprend sur les anciens setups SMC et on la juge sur des setups qu'elle n'a jamais vus.

Lit setups_smc.json (produit par smc_reperage.py), dans le meme dossier que ce programme.
Aucun ordre, aucun compte, aucun reseau. Juste des calculs.

CRITERE FIXE AVANT DE LANCER (on ne le change pas apres) :
  1. Validation "dans le temps" : on coupe l'histoire en 7 blocs de dates. L'IA apprend sur les blocs
     passes et choisit dans le bloc suivant, 5 fois (blocs 3 a 7). Un jour d'ecart est laisse entre
     l'apprentissage et le test pour qu'il n'y ait pas de fuite.
  2. Dans chaque bloc de test, on garde les 20 % de cas que l'IA note le mieux.
  3. DEMONTRE seulement si, pour au moins un des 3 modeles, TOUT ceci est vrai :
       - taux de gagnants des cas choisis >= 38 %  (soit au moins +0,14 R par cas, spread inclus)
       - un tirage au hasard de meme taille fait aussi bien dans moins de 1,7 % des cas (5 % / 3 modeles)
       - le resultat est positif (R moyen > 0) dans au moins 3 blocs sur 5
  Sinon : NON DEMONTRE.

Les infos utilisees par l'IA sont toutes connues AU MOMENT de l'entree (bougies jusqu'a la bougie de
meche incluse). On n'utilise ni la duree du trade, ni le resultat, ni le prix absolu, ni l'annee.
"""
import json, os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
except ImportError:
    print("scikit-learn n'est pas installe. Dans un terminal :  pip install scikit-learn")
    sys.exit(1)

DOSSIER = os.path.dirname(os.path.abspath(__file__))
FICHIER = os.path.join(DOSSIER, "setups_smc.json")

N_BLOCS = 7
PREMIER_TEST = 3          # on teste sur les blocs 3..7 (numerotation a partir de 1)
PART_CHOISIE = 0.20
SEUIL_GAGNANTS = 0.38
SEUIL_P = 0.05 / 3
MIN_BLOCS_POSITIFS = 3
ECART_JOURS = 1
GRAINE = 11
N_TIRAGES = 20000
N_CONTROLE = 30           # repetitions avec resultats melanges (controle du programme)


# ---------------------------------------------------------------- caracteristiques
def caracteristiques(x):
    b = np.array(x["bougies"], dtype=float)
    o, h, l, c = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    k, e = int(x["k"]), int(x["coupe"])
    s = 1.0 if x["sens"] == "achat" else -1.0
    haut, bas = x["zone"][0], x["zone"][1]
    zone_h = max(haut - bas, 1e-9)
    deb = max(k - 14, 0)
    a = float(np.mean(h[deb:k] - l[deb:k])) if k > deb else float(np.mean(h[:e] - l[:e]))
    a = max(a, 1e-9)

    # sommet de la poussee (par clotures) apres le bloc, avant la bougie de meche
    if s > 0:
        m = k + 1 + int(np.argmax(c[k + 1:e])) if e > k + 1 else k
        pic = c[m]
        recul = (pic - c[e]) / max(pic - haut, 1e-9)
        pene = (haut - l[e]) / zone_h
        meche = (min(o[e], c[e]) - l[e])
    else:
        m = k + 1 + int(np.argmin(c[k + 1:e])) if e > k + 1 else k
        pic = c[m]
        recul = (c[e] - pic) / max(bas - pic, 1e-9)
        pene = (h[e] - bas) / zone_h
        meche = (h[e] - max(o[e], c[e]))
    corps = abs(c[e] - o[e])
    couleur = 1.0 if (c[e] - o[e]) * s > 0 else 0.0

    d1 = max(e - 100, 0)
    fen = c[d1:e + 1]
    hh, ll = h[d1:e + 1].max(), l[d1:e + 1].min()
    pos = (c[e] - ll) / max(hh - ll, 1e-9)
    pos = pos if s > 0 else 1 - pos
    a100 = float(np.mean(h[d1:e + 1] - l[d1:e + 1]))
    a14 = float(np.mean(h[max(e - 13, 0):e + 1] - l[max(e - 13, 0):e + 1]))

    dt = pd.Timestamp(x["date"])
    heure = dt.hour + dt.minute / 60.0
    tf_min = {"M5": 5, "M15": 15, "M30": 30, "H1": 60}[x["tf"]]
    base = float(x["base"]) if x["base"] else 1.0

    f = {
        "tf_log": np.log(tf_min),
        "achat": 1.0 if s > 0 else 0.0,
        "heure_sin": np.sin(2 * np.pi * heure / 24),
        "heure_cos": np.cos(2 * np.pi * heure / 24),
        "asie_0_6": 1.0 if 0 <= heure < 6 else 0.0,
        "new_york_15_19": 1.0 if 15 <= heure < 19 else 0.0,
        "jour_semaine": float(dt.dayofweek),
        "poussee_atr": float(x["poussee_atr"]),
        "risque_atr": float(x["risque"]) / a,
        "zone_atr": zone_h / a,
        "age_bloc": float(e - k),
        "duree_poussee": float(m - k),
        "depuis_pic": float(e - m),
        "recul_part": float(recul),
        "penetration": float(pene),
        "meche_sur_corps": float(meche / max(corps, 1e-9)) if corps > 1e-9 else 5.0,
        "meche_atr": float(meche / a),
        "corps_atr": float(corps / a),
        "bougie_dans_le_sens": couleur,
        "tendance_30": float(s * (c[k] - c[max(k - 30, 0)]) / a),
        "tendance_100": float(s * (c[k] - c[max(k - 100, 0)]) / a),
        "position_100": float(pos),
        "volat_rel": float(a14 / max(a100, 1e-9)),
        "volat_pct": float(a / base * 1000),
    }
    f["meche_sur_corps"] = min(f["meche_sur_corps"], 5.0)
    return f


def charger():
    with open(FICHIER, encoding="utf-8") as fh:
        data = json.load(fh)
    lignes = []
    for x in data:
        if x.get("R") is None:
            continue
        f = caracteristiques(x)
        f["_id"] = x["id"]
        f["_date"] = pd.Timestamp(x["date"])
        f["_R"] = float(x["R"])
        f["_gagne"] = 1 if x["R"] > 0 else 0
        lignes.append(f)
    df = pd.DataFrame(lignes).sort_values("_date").reset_index(drop=True)
    return df


# ---------------------------------------------------------------- modeles
def modeles(graine):
    return {
        "Regression logistique": make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)),
        "Arbres boostes": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120,
                                                         min_samples_leaf=40, l2_regularization=2.0,
                                                         random_state=graine),
        "Foret aleatoire": RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=30,
                                                  n_jobs=-1, random_state=graine),
    }


def decoupe(df):
    n = len(df)
    bords = [int(round(i * n / N_BLOCS)) for i in range(N_BLOCS + 1)]
    return bords


def marche_avant(df, cols, nom, melange=False, rng=None):
    """Renvoie la liste des blocs de test : (indices choisis, indices du bloc)."""
    bords = decoupe(df)
    resultats = []
    for bloc in range(PREMIER_TEST - 1, N_BLOCS):
        t0, t1 = bords[bloc], bords[bloc + 1]
        date_test = df["_date"].iloc[t0]
        masque_train = df["_date"] < date_test - pd.Timedelta(days=ECART_JOURS)
        tr = df[masque_train]
        te = df.iloc[t0:t1]
        y = tr["_gagne"].values.copy()
        if melange:
            y = rng.permutation(y)
        mod = modeles(GRAINE)[nom]
        mod.fit(tr[cols].values, y)
        p = mod.predict_proba(te[cols].values)[:, 1]
        n_pick = int(round(PART_CHOISIE * len(te)))
        ordre = np.argsort(-p)[:n_pick]
        resultats.append((te.index.values[ordre], te.index.values, p))
    return resultats


def resume(df, res):
    picks = np.concatenate([r[0] for r in res])
    g = df.loc[picks, "_gagne"].values
    R = df.loc[picks, "_R"].values
    par_bloc = [df.loc[r[0], "_R"].mean() for r in res]
    return len(picks), g.mean(), R.mean(), par_bloc


def proba_hasard(df, res, gagnants_reels, rng):
    """Chance qu'un tirage au hasard (meme taille, dans les memes blocs) fasse au moins aussi bien."""
    tot = 0
    sims = np.zeros(N_TIRAGES, dtype=int)
    for pick, bloc, _ in res:
        N = len(bloc)
        W = int(df.loc[bloc, "_gagne"].sum())
        n = len(pick)
        sims += rng.hypergeometric(W, N - W, n, size=N_TIRAGES)
    return (np.sum(sims >= gagnants_reels) + 1) / (N_TIRAGES + 1)


def ic_par_jour(df, picks, rng, n=4000):
    """Intervalle de confiance du R moyen, en tirant des JOURS entiers (les setups d'un meme jour se ressemblent)."""
    sub = df.loc[picks]
    jours = sub["_date"].dt.date.values
    uj = np.unique(jours)
    somme = {j: sub["_R"].values[jours == j].sum() for j in uj}
    nb = {j: int((jours == j).sum()) for j in uj}
    moy = []
    for _ in range(n):
        ch = rng.choice(len(uj), len(uj))
        s = sum(somme[uj[i]] for i in ch)
        m = sum(nb[uj[i]] for i in ch)
        moy.append(s / m)
    return np.percentile(moy, [2.5, 97.5])


# ---------------------------------------------------------------- programme
def main():
    rng = np.random.default_rng(GRAINE)
    df = charger()
    cols = [c for c in df.columns if not c.startswith("_")]
    print(f"{len(df)} setups, du {df['_date'].min():%d/%m/%Y} au {df['_date'].max():%d/%m/%Y}")
    print(f"taux de gagnants de tous les setups : {df['_gagne'].mean()*100:.1f} %  "
          f"(R moyen {df['_R'].mean():+.2f})   seuil de rentabilite : 33,3 %")
    print(f"{len(cols)} informations par setup, toutes connues a l'entree.")
    bords = decoupe(df)
    for i in range(N_BLOCS):
        a, b = df['_date'].iloc[bords[i]], df['_date'].iloc[bords[i + 1] - 1]
        print(f"  bloc {i+1} : {a:%d/%m/%Y} -> {b:%d/%m/%Y}  ({bords[i+1]-bords[i]} cas, "
              f"{df['_gagne'].iloc[bords[i]:bords[i+1]].mean()*100:.0f} % gagnants)")
    print()

    verdicts = []
    sorties = {}
    for nom in modeles(GRAINE):
        res = marche_avant(df, cols, nom)
        sorties[nom] = res
        n, taux, rmoy, par_bloc = resume(df, res)
        gagn = int(round(taux * n))
        p = proba_hasard(df, res, gagn, rng)
        ic = ic_par_jour(df, np.concatenate([r[0] for r in res]), rng)
        pos = sum(1 for v in par_bloc if v > 0)

        # controle : meme chose mais en melangeant les resultats a l'apprentissage
        ctrl = []
        for _ in range(N_CONTROLE):
            rc = marche_avant(df, cols, nom, melange=True, rng=rng)
            ctrl.append(resume(df, rc)[1])
        ctrl = np.array(ctrl)

        ok = (taux >= SEUIL_GAGNANTS) and (p < SEUIL_P) and (pos >= MIN_BLOCS_POSITIFS)
        verdicts.append(ok)
        print(f"=== {nom} ===")
        print(f"  cas choisis (20 % de chaque bloc de test) : {n}")
        print(f"  gagnants : {taux*100:.1f} %   R moyen : {rmoy:+.2f}   "
              f"(intervalle a 95 % par jours : {ic[0]:+.2f} a {ic[1]:+.2f})")
        print(f"  R moyen par bloc : " + "  ".join(f"{v:+.2f}" for v in par_bloc) + f"   -> positifs : {pos}/5")
        print(f"  chance qu'un tirage au hasard fasse au moins aussi bien : {p*100:.1f} %")
        print(f"  controle (resultats melanges a l'apprentissage, {N_CONTROLE} fois) : "
              f"{ctrl.mean()*100:.1f} % de gagnants en moyenne, max {ctrl.max()*100:.1f} %")
        print(f"  -> {'REUSSI' if ok else 'RATE'}")
        print()

    print("=" * 60)
    if any(verdicts):
        print("VERDICT : DEMONTRE sur ce test (a confirmer sur des donnees encore plus recentes).")
    else:
        print("VERDICT : NON DEMONTRE. L'IA ne choisit pas mieux que le hasard sur des cas jamais vus.")
    print("=" * 60)

    # information : ce que la regression logistique regarde (apprise sur tout, donc seulement indicatif)
    mod = modeles(GRAINE)["Regression logistique"]
    mod.fit(df[cols].values, df["_gagne"].values)
    coef = mod[-1].coef_[0]
    ordre = np.argsort(-np.abs(coef))[:6]
    print("\nIndicatif seulement (apprise sur TOUS les cas, donc pas un test) : informations les plus pesantes")
    for i in ordre:
        print(f"  {cols[i]:22s} {coef[i]:+.3f}")


if __name__ == "__main__":
    main()
