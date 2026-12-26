"""
version_simple.py  -  Peut-on prédire quels setups gagnent ? (version simple, commentée ligne par ligne)

Ce programme lit le tableau setups_smc.csv (1 681 setups "order block" repérés sur l'or, avec leur résultat)
et pose une seule question :
    "Un modèle qui apprend sur les anciens setups sait-il choisir, parmi les setups récents,
     ceux qui vont gagner, mieux que le hasard ?"

Il ne passe aucun ordre et n'utilise aucun argent. Il fait 4 étapes, toujours dans le même ordre :
    ÉTAPE 1 : lire le tableau et calculer le taux de gagnants de départ
    ÉTAPE 2 : couper l'histoire en deux (passé pour apprendre, futur pour tester)
    ÉTAPE 3 : entraîner le modèle sur le passé et lui faire choisir dans le futur
    ÉTAPE 4 : comparer son choix à des choix faits au hasard

CRITÈRE FIXÉ AVANT DE LANCER (on ne le change pas après avoir vu le résultat) :
    Le modèle est jugé utile seulement si, sur les setups de TEST (qu'il n'a jamais vus) :
      1) les 20 % de setups qu'il note le mieux gagnent au moins 38 % du temps
         (le seuil de rentabilité est 33,3 %, on exige un peu plus pour avoir de la marge), ET
      2) un choix fait au hasard, de même taille, fait aussi bien dans moins de 5 % des cas.

Vocabulaire :
    setup          = une occasion de trade repérée par une règle fixe (ici : un order block)
    R              = le résultat d'un trade, en multiples du risque pris : -1 = on perd 1 fois le risque,
                     +2 = on gagne 2 fois le risque (objectif "RR 2")
    taux de gagnants = la part des setups qui ont fini à +2 (et non à -1)
    train / test   = "apprentissage" / "test" : on apprend sur l'un, on juge sur l'autre
"""

# --------------------------------------------------------------------------------------------------
# Les outils dont on a besoin
# --------------------------------------------------------------------------------------------------
import pandas as pd                                        # pandas : manipuler des tableaux (comme Excel, mais en code)
from sklearn.linear_model import LogisticRegression        # le modèle : la régression logistique (= un neurone sigmoïde)

# --------------------------------------------------------------------------------------------------
# ÉTAPE 1 : lire le tableau et calculer le taux de gagnants de départ
# --------------------------------------------------------------------------------------------------
# On lit le fichier. sep=";" : les colonnes sont séparées par des points-virgules.
# encoding="utf-8-sig" : le fichier commence par un petit caractère invisible, on dit à Python de l'ignorer.
tableau = pd.read_csv("setups_smc.csv", sep=";", encoding="utf-8-sig")

# On trie par date (du plus ancien au plus récent), au cas où ce ne serait pas déjà le cas.
# reset_index(drop=True) : on renumérote les lignes 0, 1, 2, ... après le tri.
tableau = tableau.sort_values("date").reset_index(drop=True)

# Une nouvelle colonne "gagne" : 1 si le setup a gagné (R positif), 0 s'il a perdu.
# (tableau["R"] > 0) donne Vrai/Faux pour chaque ligne ; astype(int) transforme Vrai en 1 et Faux en 0.
tableau["gagne"] = (tableau["R"] > 0).astype(int)

# On prépare les "variables" que le modèle va regarder. Elles doivent TOUTES être connues au moment d'entrer en trade.
# 1) le sens : 1 si c'est un achat, 0 si c'est une vente
tableau["sens_achat"] = (tableau["sens"] == "achat").astype(int)
# 2) l'heure de la bougie d'entrée (un nombre de 0 à 23), lue dans la colonne "date"
tableau["heure"] = pd.to_datetime(tableau["date"]).dt.hour
# On n'utilise PAS la colonne "duree" : la durée du trade n'est connue qu'APRÈS le trade.
# Si on l'utilisait, le modèle "tricherait" en regardant le futur (on appelle ça une fuite d'information).
variables = ["sens_achat", "risque", "poussee_atr", "heure"]   # la liste des colonnes que le modèle a le droit de regarder

taux_depart = tableau["gagne"].mean()   # la moyenne de 0 et de 1 = la part de 1 = le taux de gagnants
r_depart = tableau["R"].mean()          # le R moyen par trade

print("ÉTAPE 1 - Le tableau")
print("  nombre de setups            :", len(tableau))
print("  du", tableau["date"].min(), "au", tableau["date"].max())
print(f"  taux de gagnants de départ  : {taux_depart:.1%}  (il en faut 33,3 % pour ne ni gagner ni perdre)")
print(f"  R moyen par trade           : {r_depart:+.2f}  (négatif = on perd de l'argent en moyenne)")
print()

# --------------------------------------------------------------------------------------------------
# ÉTAPE 2 : couper l'histoire en deux
# --------------------------------------------------------------------------------------------------
# Le tableau est trié par date. On garde les 70 % les plus anciens pour apprendre,
# et les 30 % les plus récents pour tester. Le modèle ne verra JAMAIS les setups de test pendant l'apprentissage.
# On coupe dans le temps (et pas au hasard) parce qu'en vrai on n'a accès qu'au passé pour prédire le futur.
coupure = int(len(tableau) * 0.70)           # int(...) : le nombre entier de lignes qui font 70 %
apprentissage = tableau.iloc[:coupure]       # iloc[:coupure] = les lignes de 0 jusqu'à "coupure" (exclu)
test = tableau.iloc[coupure:].copy()         # iloc[coupure:] = les lignes de "coupure" jusqu'à la fin ; .copy() pour pouvoir ajouter une colonne

print("ÉTAPE 2 - Le découpage dans le temps")
print("  apprentissage :", len(apprentissage), "setups, du", apprentissage["date"].min(), "au", apprentissage["date"].max())
print("  test          :", len(test), "setups, du", test["date"].min(), "au", test["date"].max())
print(f"  taux de gagnants : apprentissage {apprentissage['gagne'].mean():.1%} | test {test['gagne'].mean():.1%}")
print()

# --------------------------------------------------------------------------------------------------
# ÉTAPE 3 : entraîner le modèle sur le passé, lui faire choisir dans le futur
# --------------------------------------------------------------------------------------------------
# La régression logistique calcule, pour chaque setup, une probabilité de gagner entre 0 et 1.
# C'est le même principe que le neurone sigmoïde : une somme pondérée des variables, passée dans une sigmoïde.
x_apprentissage = apprentissage[variables]   # les variables (les "indices") des setups d'apprentissage
y_apprentissage = apprentissage["gagne"]     # la réponse à prédire : 1 = gagné, 0 = perdu
modele = LogisticRegression(max_iter=1000)   # on crée le modèle ; max_iter = nombre maximum d'essais pour ajuster les poids
modele.fit(x_apprentissage, y_apprentissage) # fit = "apprends" : le modèle règle ses poids sur le passé

# Maintenant on lui montre les setups de TEST, sans leurs résultats, et il donne une probabilité pour chacun.
# predict_proba renvoie 2 colonnes : [probabilité de perdre, probabilité de gagner]. [:, 1] garde la 2e colonne.
test["proba"] = modele.predict_proba(test[variables])[:, 1]

# On garde les 20 % de setups de test que le modèle note le mieux (ceux qu'il croit les plus gagnants).
nb_choisis = int(len(test) * 0.20)                                              # combien de setups ça fait
choisis = test.sort_values("proba", ascending=False).head(nb_choisis)           # on trie du plus probable au moins probable, puis on prend les "nb_choisis" premiers

taux_modele = choisis["gagne"].mean()   # taux de gagnants parmi les setups choisis par le modèle
r_modele = choisis["R"].mean()          # R moyen parmi ces setups

print("ÉTAPE 3 - Le modèle choisit dans le test")
print("  setups choisis par le modèle :", nb_choisis, "(les 20 % qu'il note le mieux)")
print(f"  taux de gagnants des choisis : {taux_modele:.1%}   (tous les setups du test : {test['gagne'].mean():.1%})")
print(f"  R moyen des choisis          : {r_modele:+.2f}   (tous les setups du test : {test['R'].mean():+.2f})")
print()

# --------------------------------------------------------------------------------------------------
# ÉTAPE 4 : et si on avait choisi au hasard ?
# --------------------------------------------------------------------------------------------------
# Même avec un très mauvais modèle, un taux de 35 % ou 40 % peut arriver par chance quand on prend peu de cas.
# Pour savoir si le résultat du modèle est vraiment meilleur que la chance, on tire au hasard 1 000 fois
# le même nombre de setups dans le test, et on compte combien de fois le hasard fait aussi bien que le modèle.
nb_tirages = 1000          # nombre de tirages au hasard
nb_aussi_bien = 0          # compteur : combien de fois le hasard fait au moins aussi bien que le modèle
for i in range(nb_tirages):                                # on répète 1 000 fois (i vaut 0, 1, 2, ... 999)
    hasard = test.sample(n=nb_choisis, random_state=i)     # on tire nb_choisis setups au hasard (random_state=i : tirage reproductible)
    if hasard["gagne"].mean() >= taux_modele:              # si ce tirage gagne au moins autant que le modèle...
        nb_aussi_bien = nb_aussi_bien + 1                  # ... on ajoute 1 au compteur

part_hasard = nb_aussi_bien / nb_tirages   # la part des tirages au hasard qui font aussi bien que le modèle

print("ÉTAPE 4 - Comparaison au hasard")
print(f"  le hasard fait au moins aussi bien que le modèle dans {part_hasard:.1%} des {nb_tirages} tirages")
print("  (si ce nombre est grand, le modèle ne fait pas mieux que la chance)")
print()

# --------------------------------------------------------------------------------------------------
# VERDICT : on applique le critère écrit en haut du fichier, sans le modifier
# --------------------------------------------------------------------------------------------------
if taux_modele >= 0.38 and part_hasard < 0.05:
    print("VERDICT : DÉMONTRÉ sur ce test. Il faudrait le refaire sur d'autres périodes avant d'y croire.")
else:
    print("VERDICT : NON DÉMONTRÉ. Le modèle ne choisit pas mieux que le hasard, d'après le critère fixé à l'avance.")

# --------------------------------------------------------------------------------------------------
# CE QU'IL FAUT RETENIR (et pouvoir expliquer à quelqu'un)
# --------------------------------------------------------------------------------------------------
# 1. On a écrit le critère de réussite AVANT de regarder le résultat, pour ne pas le choisir après coup.
# 2. On a appris sur le passé et testé sur le futur : le modèle n'a jamais vu les setups sur lesquels on le juge.
# 3. On a comparé à un tirage au hasard : un bon chiffre ne suffit pas, il faut qu'il soit meilleur que la chance.
# 4. Limites : un seul découpage, un seul modèle, environ 100 setups choisis. Avec si peu de cas, un petit avantage
#    (quelques points de pourcentage) serait invisible. Le gros programme ia_smc.py refait ce test 5 fois, avec
#    3 modèles et des contrôles supplémentaires.
# 5. Ce qu'on observe avec le fichier fourni (setups jusqu'au 15 décembre 2026) : le modèle a appris sur le passé que
#    les achats gagnaient un peu plus que les ventes (33,6 % contre 27,8 %). Dans la période de test, c'est l'inverse
#    (25,0 % contre 36,7 %). Un lien qui existe dans le passé et disparaît dans le futur ne sert à rien pour prédire.
#    Ses choix gagnent 18,8 % : moins que la moyenne (30,7 %), mais ce n'est pas une raison de jouer "l'inverse" :
#    ce serait changer de règle après avoir vu le résultat, et l'écart (environ 2,6 écarts-types, sur 101 cas)
#    est trop fragile pour s'y fier.
