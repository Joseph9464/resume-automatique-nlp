"""
utils.py
========
Fonctions utilitaires pour le pipeline de résumé automatique abstractif.

Fonctions principales :
- preprocess_function : tokenize un batch d'exemples (article + résumé)
- generate_summary    : génère un résumé abstractif pour un texte donné
- print_examples      : affiche côte à côte article / référence / résumé généré
"""

from __future__ import annotations

from typing import Any

import numpy as np
import evaluate
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from config import config

# Métrique ROUGE chargée une seule fois (évite les rechargements répétés).
_rouge_metric = evaluate.load("rouge")


def preprocess_function(
    examples: dict[str, list[str]],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, list[list[int]]]:
    """Tokenize un batch d'articles et de résumés de référence.

    Args:
        examples: batch issu de `dataset.map(..., batched=True)`, avec les
            colonnes "article" (texte source) et "highlights" (résumé cible).
        tokenizer: tokenizer Hugging Face associé au modèle utilisé.

    Returns:
        Dictionnaire contenant `input_ids`, `attention_mask` (pour l'article)
        et `labels` (pour le résumé cible), prêt pour le `Trainer`.
    """
    inputs = examples["article"]

    # T5 nécessite un préfixe de tâche explicite ("summarize: "), contrairement à BART.
    if "t5" in tokenizer.name_or_path.lower():
        inputs = [config.T5_PREFIX + text for text in inputs]

    model_inputs = tokenizer(
        inputs,
        max_length=config.MAX_INPUT_LENGTH,
        truncation=True,
    )

    labels = tokenizer(
        text_target=examples["highlights"],
        max_length=config.MAX_TARGET_LENGTH,
        truncation=True,
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def compute_metrics(
    eval_preds: tuple[np.ndarray, np.ndarray],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, float]:
    """Calcule les scores ROUGE (1, 2, L) entre résumés générés et références.

    Args:
        eval_preds: tuple (predictions, labels) fourni par le `Trainer`
            (logits/ids générés et ids de référence).
        tokenizer: tokenizer utilisé pour décoder les ids en texte.

    Returns:
        Dictionnaire des scores ROUGE arrondis, exploitable directement par
        `Trainer.evaluate()` / affichage dans les logs.
    """
    predictions, labels = eval_preds

    if isinstance(predictions, tuple):
        predictions = predictions[0]

    # Remplace les -100 (padding utilisé par le Trainer pour aligner des
    # séquences générées de longueurs différentes entre batches) par le
    # pad_token_id avant décodage, aussi bien pour les prédictions que les labels.
    predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    result = _rouge_metric.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        use_stemmer=True,
    )

    return {key: round(value * 100, 2) for key, value in result.items()}


def generate_summary(
    text: str,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str = "cpu",
) -> str:
    """Génère un résumé abstractif pour un texte donné (beam search).

    Args:
        text: article source (texte brut, non tokenizé).
        model: modèle seq2seq fine-tuné (BART ou T5).
        tokenizer: tokenizer associé au modèle.
        device: device sur lequel exécuter l'inférence ("cuda" ou "cpu").

    Returns:
        Résumé généré sous forme de chaîne de caractères.
    """
    if "t5" in tokenizer.name_or_path.lower():
        text = config.T5_PREFIX + text

    inputs = tokenizer(
        text,
        max_length=config.MAX_INPUT_LENGTH,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    summary_ids = model.generate(
        **inputs,
        max_length=config.MAX_TARGET_LENGTH,
        num_beams=config.NUM_BEAMS,
        length_penalty=config.LENGTH_PENALTY,
        no_repeat_ngram_size=config.NO_REPEAT_NGRAM_SIZE,
        early_stopping=True,
    )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def print_examples(
    articles: list[str],
    references: list[str],
    generated: list[str],
    n: int = 3,
) -> None:
    """Affiche côte à côte article original, résumé de référence et résumé généré.

    Args:
        articles: liste des textes sources.
        references: liste des résumés de référence (gold).
        generated: liste des résumés générés par le modèle.
        n: nombre d'exemples à afficher.
    """
    n = min(n, len(articles))
    for i in range(n):
        print("=" * 100)
        print(f"EXEMPLE {i + 1}")
        print("=" * 100)
        print(f"\n--- ARTICLE ORIGINAL ---\n{articles[i][:1000]}...")
        print(f"\n--- RÉSUMÉ DE RÉFÉRENCE ---\n{references[i]}")
        print(f"\n--- RÉSUMÉ GÉNÉRÉ ---\n{generated[i]}\n")
