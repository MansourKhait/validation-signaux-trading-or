# Validation statistique de signaux de trading sur l'or : machine learning et tests contre le hasard

*Peut-on trier des setups SMC avec une IA ? Un test honnête sur l'or.*

**Résultat en une ligne : non.** Sur 1 681 setups d'order block repérés sur l'or (XAUUSD) en trois ans, ni une règle simple, ni trois modèles d'IA, ni un autre objectif de gain, ni mon propre œil (332 cas jugés à la main) ne font mieux que le hasard. Ce dépôt documente la méthode, parce qu'un résultat négatif propre est plus utile qu'un résultat positif obtenu par erreur.

> Aucun ordre n'est passé par ces programmes, aucun argent réel n'a été utilisé. Ce n'est pas un conseil en investissement.

**Par où commencer :** le dossier `version_simple/` contient la version courte du projet (un seul fichier, 4 étapes, chaque ligne commentée). Les autres programmes, plus complets, sont les détails de la méthode.


## La question

Le schéma testé (« order block » en Smart Money Concepts) :

1. une bougie baissière suivie d'une grosse poussée haussière (≥ 3 bougies moyennes, mesurée sur les clôtures) ;
2. le prix redescend et revient sur la bougie baissière (la zone) ;
3. une bougie vient mécher dans la zone et clôture au-dessus : entrée à la clôture ;
4. stop sous la zone (+ 0,2 ATR), objectif = 2 fois le risque, spread compris. Les ventes sont le schéma inversé.

Question : parmi tous ces setups, peut-on identifier à l'avance ceux qui gagnent ? Le seuil de rentabilité à RR 2 est de 33,3 % de gagnants.

## Données

Or (XAUUSD), compte démo MetaTrader 5, bougies M5, M15, M30 et H1, du 1er déc. 2023 au 15 déc. 2026 (M5 : depuis juillet 2025 seulement, MT5 plafonne l'historique à environ 100 000 bougies). Le spread de chaque bougie est pris en compte. 2 722 setups repérés, 1 681 après avoir retiré le même mouvement vu deux fois sur des échelles différentes.

## Méthode

- **Le critère de réussite est écrit avant chaque test** (en tête de chaque programme) et n'est jamais retouché ensuite.
- **Validation dans le temps** : l'histoire est coupée en 7 blocs de dates. L'IA apprend sur le passé (avec un jour d'écart), puis choisit dans le bloc suivant qu'elle n'a jamais vu. 5 tests de suite.
- **Comparaison au hasard** : combien de fois un tirage au hasard de même taille fait-il aussi bien ? Les intervalles sont calculés en tirant des jours entiers (les setups d'un même jour se ressemblent).
- **Contrôles** : l'IA entraînée sur des résultats mélangés retombe sur le taux de base ; un indice artificiel glissé dans les données est bien détecté par les trois modèles (le test sait voir un avantage quand il existe).
- **Pas de fuite d'information** : les 24 caractéristiques de l'IA sont toutes connues à l'entrée. Ni la durée du trade, ni le prix absolu, ni l'année.
- Plusieurs corrections de seuil quand plusieurs modèles ou objectifs sont comparés.

## Résultats

| Test | Résultat | Verdict |
|---|---|---|
| Tous les setups (RR 2) | 30,6 % de gagnants, −0,08 R par trade | sous le seuil de 33,3 % |
| IA : régression logistique | 30,4 % sur les cas choisis, un tirage au hasard fait aussi bien dans 50 % des cas | non démontré |
| IA : arbres boostés | 29,6 %, hasard 63 % | non démontré |
| IA : forêt aléatoire | 27,5 %, hasard 87 % | non démontré |
| Autres objectifs (RR 1 à 5, panier 2+3+4) | de −0,03 à −0,09 R par trade, aucun intervalle au-dessus de 0 | non démontré |
| Mon œil : 332 cas jugés, 29 pris | 9 gagnants (31 %), −0,07 R par cas pris | non démontré |
| Profil de volume (POC) | 728 trades sur 3 ans, −0,06 R ; fait mieux que 52 % de faux niveaux au hasard | non démontré |

Détail des sorties dans `resultats/`.

Un point instructif : mes 137 premiers cas pris avaient l'air bons (6 gagnants sur 11, +0,64 R). Les 195 cas suivants ont fait 3 gagnants sur 18. Une petite série chanceuse, confirmée seulement par un second échantillon indépendant.

## Limites

- Un seul instrument (l'or), des bougies de 5 minutes à 1 heure, une seule version mécanique du schéma. Une version discrétionnaire avec plus de contexte (échelle de temps supérieure, liquidité, annonces, gestion du trade) n'est pas testée.
- 1 681 setups, c'est peu pour détecter un petit avantage : le test voit un avantage net, pas un avantage de l'ordre de +0,05 R.
- Historique M5 court (17 mois), données d'un compte démo.
- Ces résultats ne disent pas que le SMC ne marche jamais, seulement que cette version, sur ces données, n'a pas montré d'avantage.

## Contenu

| Fichier | Rôle |
|---|---|
| `version_simple/` | la version courte et commentée : lecture des données, découpage dans le temps, régression logistique, comparaison au hasard |
| `telecharger_3ans.py` | télécharge l'historique depuis MetaTrader 5 (compte démo) |
| `smc_reperage.py` | repère tous les setups et calcule leur résultat (`setups_smc.json`, `setups_smc.csv`) |
| `smc_quiz.py` | fabrique `quiz_smc.html` : page locale « j'aurais pris ce trade ou non ? » |
| `analyse_quiz.py` | compare les cas pris à la main au hasard |
| `ia_smc.py` | IA : validation dans le temps, trois modèles, contrôles |
| `rr_smc.py` | rejoue chaque setup avec un objectif de 1 à 5 fois le risque |
| `volume_profile.py` | stratégie du profil de volume (POC, VAH, VAL) avec contrôle sur faux niveaux |
| `resultats/` | sorties des programmes et mes réponses au quiz |

## Reproduire

```
pip install -r requirements.txt
python telecharger_3ans.py      # MetaTrader 5 ouvert (compte démo), Max barres illimité
python smc_reperage.py
python ia_smc.py
python rr_smc.py
python volume_profile.py
python smc_quiz.py              # puis ouvrir quiz_smc.html, répondre, exporter la ligne dans resultats/reponses_quiz.txt
python analyse_quiz.py
```

Pour la version courte seulement (aucun téléchargement nécessaire, le tableau des setups est fourni) :

```
cd version_simple
python version_simple.py
```

L'historique téléchargé change avec la date, donc les chiffres exacts peuvent varier un peu.

## Ce que j'en retiens

- Fixer le critère avant le test, sinon on trouve toujours quelque chose.
- Valider sur des données que le modèle n'a jamais vues.
- Un bon début sur un petit échantillon n'est pas un résultat.
- Le résultat d'un trade est très bruité : même une bonne IA a besoin de beaucoup de cas pour séparer le signal du hasard.
