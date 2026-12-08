# Prédiction de l’origine culinaire d’une recette à partir de ses ingrédients

**Rapport de projet — version de travail**  
**Cours :** Machine Learning  
**Équipe :** à compléter  
**Auteurs :** à compléter  
**Date :** à compléter

> Ce rapport décrit les expériences actuellement implémentées et exécutées dans [`Lab4.ipynb`](./Lab4.ipynb). Les auteurs doivent vérifier les résultats, compléter les informations manquantes et être capables de défendre leurs choix.

## Résumé

Ce projet prédit la cuisine d’origine d’une recette à partir de sa liste d’ingrédients. Le jeu d’entraînement fourni contient 39 774 recettes réparties entre 20 cuisines. La représentation textuelle des ingrédients est transformée par TF-IDF, puis classée avec une baseline Multinomial Naive Bayes, un SVM linéaire optimisé par validation croisée et un petit réseau de neurones (MLP). Un vote majoritaire entre les modèles Naive Bayes et SVM est également évalué.

Le découpage stratifié réserve 70 % des données à l’entraînement, 15 % à la validation et 15 % au test. Les modèles et hyperparamètres sont choisis sans utiliser le test. Le SVM linéaire est retenu sur la validation avec un macro-F1 de 0,7163. Sur le test, il obtient une accuracy de 0,7852 et un macro-F1 de 0,7133, contre respectivement 0,6683 et 0,4434 pour la baseline Naive Bayes. Le gain d’accuracy est de 11,68 points de pourcentage par rapport à cette baseline.

## 1. Problème et objectif

La tâche est une classification multiclasse : à partir des ingrédients d’une recette, prédire l’une des 20 étiquettes de cuisine. Elle peut aider à catégoriser et rechercher des recettes, mais l’étiquette représente une origine culinaire simplifiée et parfois ambiguë. Une recette ne peut pas toujours être attribuée sans équivoque à une seule cuisine.

Les objectifs mesurables indiqués dans la spécification du projet sont notamment :

- obtenir au moins 70 % d’accuracy et un macro-F1 supérieur à 0,55 sur le test pour la baseline ;
- dépasser l’accuracy de la baseline d’au moins cinq points avec un modèle avancé ;
- analyser les confusions entre cuisines et tenir compte du déséquilibre des classes.

Le classifieur majoritaire de référence atteint 19,71 % d’accuracy en validation. Il illustre pourquoi l’accuracy seule ne suffit pas : une prédiction constante favorisant la cuisine la plus fréquente donne un score non nul sans apprendre les distinctions entre les cuisines.

**Résultat par rapport aux objectifs :** le modèle avancé dépasse bien la baseline de plus de cinq points d’accuracy. En revanche, la baseline testée n’atteint pas les seuils de 70 % d’accuracy ni de 0,55 de macro-F1 sur le test. Ces seuils restent donc non satisfaits par la baseline actuelle.

## 2. Données et préparation

Le fichier fourni `train.json` contient **39 774 recettes** et **20 cuisines**. Chaque entrée comporte une étiquette `cuisine` et une liste d’`ingredients`. Dans le notebook, les recettes sans ingrédients sont vérifiées et provoquent une erreur explicite si elles sont présentes.

La préparation implémentée :

1. supprime les espaces superflus et met les ingrédients en minuscules ;
2. élimine les doublons d’ingrédients au sein d’une recette ;
3. trie les ingrédients et les assemble en un texte par recette ;
4. applique `TfidfVectorizer` à l’intérieur d’un pipeline scikit-learn.

Les données sont divisées de façon stratifiée avec une graine fixe :

| Ensemble | Recettes | Proportion approximative |
|---|---:|---:|
| Entraînement | 27 841 | 70 % |
| Validation | 5 966 | 15 % |
| Test | 5 967 | 15 % |

La stratification conserve au mieux la répartition des cuisines entre les ensembles. Le test reste à l’écart de la sélection des modèles. Les transformations TF-IDF sont intégrées aux pipelines afin qu’elles soient réapprises dans chaque pli de validation croisée et ne voient pas les exemples de validation du pli.

**Écart avec la représentation décrite dans la spécification :** la spécification mentionne une représentation multi-hot des ingrédients pour la baseline, alors que le notebook actuel utilise TF-IDF. Cette variante textuelle est adaptée aux pipelines testés, mais cet écart doit être justifié dans la remise ou la baseline multi-hot doit être ajoutée si l’enseignant l’exige.

## 3. Protocole expérimental

- **Métrique de sélection :** macro-F1, afin que chaque cuisine contribue également au score malgré les classes de tailles différentes.
- **Validation croisée :** cinq plis stratifiés sur l’ensemble d’entraînement, avec mélange des données et graine fixe.
- **Sélection finale entre candidats :** macro-F1 sur l’ensemble de validation ; l’accuracy sert de critère secondaire en cas d’égalité.
- **Évaluation finale :** après sélection, les modèles évalués sont réentraînés sur train + validation, puis évalués sur le test réservé.
- **Comparabilité :** la baseline et le modèle sélectionné utilisent le même découpage et le même test.

Ce protocole limite les fuites de prétraitement et évite de choisir les paramètres en fonction du test. Le résultat de test sert à rapporter les performances finales, pas à modifier le modèle.

## 4. Modèles et réglage

### 4.1 Baseline : Multinomial Naive Bayes

La baseline est un pipeline `TfidfVectorizer` + `MultinomialNB`. Naive Bayes est rapide et constitue un point de comparaison classique pour des données textuelles représentées par des caractéristiques non négatives.

La recherche sur la baseline fait varier :

- `tfidf__ngram_range` : unigrammes `(1, 1)` ou unigrammes et bigrammes `(1, 2)` ;
- `tfidf__min_df` : `1`, `2` ou `3` ;
- `classifier__alpha` : `0.1`, `0.5` ou `1.0`.

Les meilleurs paramètres observés sont `alpha=0.1`, `min_df=3` et `ngram_range=(1, 2)`. Le meilleur macro-F1 moyen annoncé par la recherche est **0,6441**.

Pour la baseline initiale non optimisée, la validation croisée donne une accuracy moyenne de **0,6553** (écart-type **0,0035**) et un macro-F1 moyen de **0,4166** (écart-type **0,0053**).

### 4.2 Modèle avancé : SVM linéaire

Le SVM avancé est un pipeline TF-IDF + `LinearSVC`. La frontière linéaire est adaptée à une représentation textuelle creuse et de grande dimension. `class_weight='balanced'` ajuste les poids selon la fréquence des classes.

La recherche fait varier :

- `tfidf__ngram_range` : `(1, 1)` ou `(1, 2)` ;
- `tfidf__min_df` : `1` ou `2` ;
- `classifier__C` : `0.1`, `1` ou `10`.

Les meilleurs paramètres sont `C=1`, `min_df=1` et `ngram_range=(1, 2)`. Le macro-F1 moyen de validation croisée rapporté est **0,7118**.

### 4.3 Modèle hors programme : petit réseau de neurones

Un perceptron multicouche (`MLPClassifier`) sert de modèle non linéaire hors programme, conformément à l’option « small neural network » de la spécification. Il reçoit des caractéristiques TF-IDF avec unigrammes et bigrammes (`min_df=2`). La recherche compare une couche cachée de 64 ou 128 neurones et deux valeurs de régularisation L2 (`alpha=0.0001` ou `0.001`). L’arrêt anticipé est activé pour limiter le surapprentissage ; le modèle est ajusté avec une validation croisée stratifiée à cinq plis et sélectionné sur macro-F1.

Les meilleurs paramètres observés sont une couche cachée de 64 neurones et `alpha=0.001`. Son macro-F1 moyen en validation croisée est **0,7096**. Cette comparaison est expérimentale : la performance observée ne prouve pas qu’un réseau de neurones soit systématiquement inférieur au SVM.

### 4.4 Vote majoritaire

Un `VotingClassifier` en mode `hard` combine les prédictions du Naive Bayes optimisé et du SVM optimisé. Le vote atteint un macro-F1 de **0,6783** et une accuracy de **0,7665** sur la validation. Il fait moins bien que le SVM seul et n’est donc pas sélectionné. Une combinaison de modèles n’améliore pas automatiquement les performances.

## 5. Résultats

### 5.1 Comparaison sur la validation

| Modèle | Accuracy | Macro-F1 |
|---|---:|---:|
| Baseline Naive Bayes | 0,6695 | 0,4383 |
| Naive Bayes optimisé | 0,7481 | 0,6451 |
| SVM linéaire optimisé | **0,7922** | **0,7163** |
| Petit réseau de neurones (MLP) | 0,7893 | 0,7064 |
| Vote majoritaire | 0,7665 | 0,6783 |

Le SVM linéaire est retenu sur la base de son macro-F1 de validation.

### 5.2 Évaluation finale sur le test

| Modèle réentraîné sur train + validation | Accuracy | Macro-F1 |
|---|---:|---:|
| Baseline Naive Bayes | 0,6683 | 0,4434 |
| SVM linéaire sélectionné | **0,7852** | **0,7133** |
| Petit réseau de neurones (MLP) | 0,7836 | 0,7091 |

Le gain d’accuracy du SVM sur la baseline est de **11,68 points de pourcentage**, supérieur à l’objectif de cinq points. Son macro-F1 progresse de **0,2699**.

Les scores du SVM sont proches entre validation croisée (**0,7118**), validation (**0,7163**) et test (**0,7133**). Cette proximité est encourageante pour ce découpage, mais ne constitue pas une garantie de performance sur d’autres échantillons.

### 5.3 Résultats par cuisine

Sur le test, le macro-F1 par cuisine du SVM varie. Parmi les meilleurs scores figurent Mexican (**0,911**), Indian (**0,888**) et Italian (**0,853**). Les scores plus faibles comprennent Russian (**0,503**), British (**0,500**), Irish (**0,532**) et Spanish (**0,530**). Les cuisines avec peu d’exemples ont des estimations plus incertaines.

Les principales confusions du SVM sur le test sont Italian prédit comme French (61 cas), French prédit comme Italian (43), Southern US prédit comme Cajun-Creole (36), puis Italian prédit comme Greek (30). Ces erreurs sont cohérentes avec un chevauchement possible des ingrédients et des étiquettes culinaires, mais cette explication demeure une hypothèse à vérifier en examinant les recettes concernées.

## 6. Discussion et limites

1. **Gain net par rapport à la baseline.** Le SVM améliore à la fois l’accuracy et le macro-F1 sur le test. Son score macro-F1 suggère une meilleure performance moyenne sur les cuisines, pas seulement sur les classes fréquentes. Le MLP donne des résultats proches mais légèrement inférieurs au SVM sur ce découpage.
2. **Déséquilibre des classes.** Les fréquences inégales rendent l’accuracy insuffisante comme métrique unique. Le macro-F1 et les métriques par cuisine sont donc nécessaires. `class_weight='balanced'` est utilisé pour le SVM.
3. **Classes difficiles.** Les confusions les plus fréquentes concernent Italian/French et Southern US/Cajun-Creole. Les frontières entre ces catégories et le partage d’ingrédients sont des explications possibles, à vérifier par l’examen des recettes mal classées.
4. **Étiquettes et données.** Les frontières entre cuisines peuvent être discutables, les recettes peuvent combiner plusieurs traditions, et le jeu peut refléter un biais vers les recettes publiées en ligne et en anglais.
5. **Représentation.** TF-IDF exploite les ingrédients comme des termes et les bigrammes comme des associations de termes. La comparaison avec la baseline multi-hot prescrite par la spécification reste à faire ou à justifier.
6. **Validation et incertitude.** Une seule séparation train/validation/test est rapportée. Aucun intervalle de confiance ni test statistique comparant les modèles n’est fourni ; les écarts observés doivent donc être interprétés comme des résultats de cette expérience.
7. **Risque de recettes proches.** Le notebook ne rapporte pas de déduplication globale des recettes entre partitions. Des recettes identiques ou très similaires réparties entre train et test pourraient rendre l’évaluation trop optimiste ; il est recommandé de vérifier ce risque.
8. **Ensemble.** Le vote majoritaire a été testé, mais ne dépasse pas le SVM seul sur validation. Il n’est donc pas sélectionné comme modèle final.

## 7. Conclusion

Dans l’expérience actuelle, le SVM linéaire avec TF-IDF est le meilleur modèle comparé. Il obtient un macro-F1 test de **0,7133** et une accuracy test de **0,7852**, dépassant la baseline Naive Bayes de **11,68 points d’accuracy** et le MLP de **0,16 point d’accuracy**. Le vote majoritaire entre les deux pipelines n’apporte pas de gain sur validation.

Le gain du modèle avancé répond à l’objectif d’amélioration de cinq points d’accuracy. En revanche, la baseline n’atteint pas les seuils de 70 % d’accuracy et de 0,55 de macro-F1 indiqués dans la spécification. La conclusion reste circonscrite au protocole et aux données disponibles.

## 8. Travail restant avant une remise finale

- Vérifier la plus grande classe, la plus petite classe et le taux de déséquilibre à partir des comptes exacts.
- Vérifier s’il existe des recettes identiques ou quasi identiques dans des partitions différentes.
- Ajouter et évaluer une baseline multi-hot si la conformité stricte à la spécification est requise.
- Justifier plus en détail le choix du MLP et vérifier les références bibliographiques avant la remise.
- Compléter les noms des auteurs, l’affiliation, la date et la source exacte des données.
- Pour un groupe de quatre, joindre également les livrables IA requis par le guide dans `/ai-governance` : `PROMPT_LOG.md` et `AI_AUDIT.md`. L’audit doit documenter des erreurs réellement observées et corrigées ; ne pas inventer d’exemples.
- Vérifier chaque résultat, citation et décision avant soumission et préparer les réponses pour la défense orale.

## Références

1. Cortes, C. et Vapnik, V. (1995). “Support-vector networks.” *Machine Learning*, 20, 273–297. https://doi.org/10.1007/BF00994018
2. McCallum, A. et Nigam, K. (1998). “A comparison of event models for Naive Bayes text classification.” *AAAI-98 Workshop on Learning for Text Categorization*, 41–48. https://www.cs.cmu.edu/~knigam/papers/multinomial-aaaiws98.pdf
3. Rumelhart, D. E., Hinton, G. E. et Williams, R. J. (1986). “Learning representations by back-propagating errors.” *Nature*, 323, 533–536. https://doi.org/10.1038/323533a0
4. Scikit-learn developers. Documentation de `TfidfVectorizer`, `MultinomialNB`, `LinearSVC`, `MLPClassifier`, `GridSearchCV` et `classification_report`. https://scikit-learn.org/stable/
5. De Vinci — *Project Guidelines ML 2026* et spécification du projet « Cuisine Origin Prediction from Recipe Ingredients » fournies avec le cours.
