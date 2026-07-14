# Architecture du pipeline

## Vue d'ensemble

Ce projet implémente un pipeline de **résumé automatique abstractif**
(le résumé est *généré* mot par mot par un modèle de langage, et non
extrait tel quel du texte source) basé sur un modèle **seq2seq
Transformer** (BART ou T5) fine-tuné sur le dataset **CNN/DailyMail**.

## Schéma du pipeline

```
                ┌─────────────────────┐
                │   Article brut       │
                │  (CNN/DailyMail)      │
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │    Prétraitement      │
                │ (nettoyage, ajout du  │
                │  préfixe "summarize:" │
                │  si modèle T5)         │
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │     Tokenization       │
                │ (BartTokenizer /       │
                │  T5Tokenizer)          │
                │  → input_ids           │
                │  → attention_mask      │
                │  → labels (résumé)     │
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │  Modèle Seq2Seq        │
                │  (facebook/bart-base   │
                │   ou t5-small)         │
                │  Encoder-Decoder       │
                │  Transformer           │
                │  → fine-tuning via     │
                │    Seq2SeqTrainer      │
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │  Génération (decode)   │
                │  Beam search           │
                │  (num_beams=4,         │
                │   no_repeat_ngram=3)   │
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │   Résumé généré        │
                │  (texte abstractif)    │
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │  Évaluation ROUGE      │
                │  (ROUGE-1, ROUGE-2,    │
                │   ROUGE-L, ROUGE-Lsum) │
                │  comparaison vs         │
                │  résumé de référence    │
                └─────────────────────┘
```

## Détail des étapes

### 1. Article (entrée)
Texte brut d'un article de presse (colonne `article` du dataset
CNN/DailyMail), accompagné de son résumé de référence humain
(colonne `highlights`).

### 2. Prétraitement
- Extraction des champs `article` / `highlights`.
- Ajout du préfixe de tâche `"summarize: "` si le modèle est T5
  (nécessaire car T5 est multi-tâches ; BART n'en a pas besoin).

### 3. Tokenization
- Encodage de l'article en `input_ids` / `attention_mask`
  (troncature à `MAX_INPUT_LENGTH` tokens).
- Encodage du résumé de référence en `labels`
  (troncature à `MAX_TARGET_LENGTH` tokens).
- Le `DataCollatorForSeq2Seq` gère le padding dynamique par batch et
  remplace le padding des labels par `-100` (ignoré par la loss).

### 4. Modèle Seq2Seq (BART / T5)
Architecture **encoder-decoder Transformer** pré-entraînée :
- L'**encoder** lit l'article et produit une représentation contextuelle.
- Le **decoder** génère le résumé token par token, en s'appuyant sur
  l'attention croisée avec l'encoder (auto-régressif).
- Fine-tuning supervisé via `Seq2SeqTrainer` avec la loss
  cross-entropy sur les tokens du résumé de référence.

### 5. Génération
Au moment de l'inférence, le decoder génère le résumé via **beam
search** (recherche des séquences les plus probables), avec pénalité
de longueur et interdiction de répétition de n-grammes pour éviter les
boucles.

### 6. Évaluation ROUGE
Comparaison du résumé généré au résumé de référence via les métriques
**ROUGE-1** (unigrammes), **ROUGE-2** (bigrammes), **ROUGE-L**
(plus longue sous-séquence commune) et **ROUGE-Lsum**.

## Choix techniques

| Aspect | Choix | Justification |
|---|---|---|
| Modèle | `facebook/bart-base` (ou `t5-small`) | Bon compromis qualité/légèreté, compatible Colab GPU gratuit |
| Dataset | `cnn_dailymail` v3.0.0 | Standard académique pour le résumé abstractif, disponible sur Hugging Face Hub |
| Framework | PyTorch + Transformers `Seq2SeqTrainer` | API haut niveau, gère automatiquement l'entraînement, l'évaluation et le mixed precision |
| Métrique | ROUGE (via `evaluate`) | Métrique standard pour la génération de résumés |
| Sous-échantillonnage | Sous-ensemble configurable (`config.py`) | Permet un entraînement rapide sur GPU Colab gratuit (T4) en temps limité |
