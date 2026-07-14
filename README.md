# Génération automatique de résumés d'articles (Abstractive Summarization)

Projet universitaire de Traitement Automatique du Langage Naturel (NLP) :
fine-tuning d'un modèle Transformer seq2seq (BART / T5) pour générer des
résumés **abstractifs** (reformulés, non copiés-collés) d'articles de
presse, sur le dataset **CNN/DailyMail**.

## Description du projet

Contrairement au résumé **extractif** (qui sélectionne des phrases
existantes du texte), ce projet réalise un résumé **abstractif** : le
modèle génère de nouvelles phrases qui synthétisent le contenu de
l'article, exactement comme le ferait un rédacteur humain.

Le pipeline complet couvre : chargement du dataset, prétraitement,
tokenization, fine-tuning supervisé d'un modèle pré-entraîné, évaluation
quantitative (ROUGE) et génération qualitative sur de nouveaux articles.

Voir [architecture.md](architecture.md) pour le détail du pipeline.

## Architecture

```
Article → Prétraitement → Tokenization → BART (encoder-decoder) → Résumé généré → Évaluation ROUGE
```

Modèle **encoder-decoder Transformer**, fine-tuné via `Seq2SeqTrainer`
(Hugging Face `transformers`), avec génération par **beam search**.

Détails complets : [architecture.md](architecture.md)

## Dataset utilisé

- **Nom** : [`cnn_dailymail`](https://huggingface.co/datasets/cnn_dailymail) (version `3.0.0`)
- **Source** : Hugging Face Datasets Hub
- **Contenu** : articles de presse (CNN, Daily Mail) et leurs résumés de
  référence rédigés par des humains (`highlights`)
- **Usage** : un sous-ensemble configurable (`config.py`) est utilisé par
  défaut pour permettre un entraînement rapide sur GPU Colab gratuit ;
  le dataset complet (~287k / 13k / 11k exemples train/val/test) peut être
  utilisé en mettant `TRAIN_SUBSET_SIZE = None`.

## Modèle utilisé

- **Modèle principal** : [`facebook/bart-base`](https://huggingface.co/facebook/bart-base)
  (encoder-decoder Transformer pré-entraîné, 139M paramètres)
- **Alternative plus légère** : `t5-small` (60M paramètres), configurable
  dans [config.py](config.py) via `MODEL_NAME`

## Structure du projet

```
.
├── notebook.ipynb      # Notebook principal (exécutable sur Google Colab)
├── config.py            # Tous les hyperparamètres centralisés
├── utils.py             # Fonctions utilitaires (preprocess, generate, print)
├── app.py                # Interface web Streamlit (démo interactive)
├── requirements.txt     # Dépendances Python
├── architecture.md      # Description détaillée du pipeline
└── README.md            # Ce fichier
```

## Installation

### Sur Google Colab (recommandé)

1. Ouvrir `notebook.ipynb` dans [Google Colab](https://colab.research.google.com/).
2. Activer un GPU : `Exécution` → `Modifier le type d'exécution` → `GPU` (T4).
3. Exécuter les cellules de la première à la dernière — le notebook
   installe automatiquement toutes les dépendances.

### En local

```bash
python -m venv venv
source venv/bin/activate  # ou venv\Scripts\activate sous Windows
pip install -r requirements.txt
```

## Exécution

```bash
jupyter notebook notebook.ipynb
```

Ou directement sur Colab (aucune modification nécessaire, GPU détecté
automatiquement).

Le notebook exécute dans l'ordre :
1. Installation des bibliothèques
2. Chargement et exploration du dataset CNN/DailyMail
3. Prétraitement et tokenization
4. Fine-tuning du modèle (`facebook/bart-base`) via `Seq2SeqTrainer`
5. Sauvegarde du modèle fine-tuné
6. Évaluation ROUGE sur le jeu de test
7. Génération de résumés sur de nouveaux articles avec affichage
   article original / résumé de référence / résumé généré

## Interface web (Streamlit)

Une démo interactive permet de tester le modèle sur n'importe quel article,
sans repasser par le notebook :

```bash
streamlit run app.py
```

- Charge automatiquement le modèle fine-tuné (`config.OUTPUT_DIR`) s'il
  existe, sinon propose le modèle pré-entraîné (`config.MODEL_NAME`) depuis
  le Hub.
- Zone de texte libre + exemples rapides pré-remplis.
- Réglage en direct du nombre de beams et de la longueur maximale du résumé.
- Affiche le résumé généré ainsi que le taux de compression (mots résumé /
  mots article).

Le modèle fine-tuné doit avoir été entraîné et sauvegardé au préalable
(section 14 du notebook) pour apparaître dans les options.

## Résultats attendus

Avec la configuration par défaut (sous-échantillon de ~3000 exemples,
3 epochs, `facebook/bart-base`), on peut s'attendre à des scores de
l'ordre de :

| Métrique | Score approximatif |
|---|---|
| ROUGE-1 | 35 - 42 |
| ROUGE-2 | 15 - 20 |
| ROUGE-L | 25 - 30 |

*(Les scores exacts varient selon la taille du sous-échantillon, le
nombre d'epochs et la seed. Un entraînement sur le dataset complet avec
plus d'epochs améliore sensiblement ces résultats, au prix d'un temps
d'entraînement plus long.)*

Qualitativement, les résumés générés doivent être **cohérents,
grammaticalement corrects et fidèles** au contenu de l'article, tout en
étant reformulés (non copiés mot pour mot).

## Reproductibilité

- Seed fixée (`config.SEED = 42`) pour le split du dataset, le shuffling
  et l'initialisation.
- Toutes les versions de dépendances sont épinglées dans
  `requirements.txt`.
- Tous les hyperparamètres sont centralisés dans `config.py`.

## Auteurs

Projet réalisé dans le cadre d'un cours de NLP / Deep Learning.
