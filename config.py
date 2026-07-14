"""
config.py
=========
Centralisation de tous les hyperparamètres et chemins du projet de résumé
automatique abstractif (fine-tuning BART/T5 sur CNN/DailyMail).

Modifier ce fichier est le SEUL endroit nécessaire pour changer le modèle,
les longueurs de séquence, ou les hyperparamètres d'entraînement.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    DATASET_NAME: str = "cnn_dailymail"
    DATASET_VERSION: str = "3.0.0"

    # Sous-échantillonnage pour un entraînement rapide sur Colab (GPU gratuit).
    # Mettre à None pour utiliser le dataset complet (~287k exemples train).
    TRAIN_SUBSET_SIZE: int | None = 3000
    VAL_SUBSET_SIZE: int | None = 300
    TEST_SUBSET_SIZE: int | None = 300

    # ------------------------------------------------------------------
    # Modèle
    # ------------------------------------------------------------------
    # "facebook/bart-base" : meilleure qualité, plus lourd.
    # "t5-small"           : plus léger, plus rapide, moins précis.
    MODEL_NAME: str = "facebook/bart-base"

    # Préfixe requis par T5 (ignoré automatiquement si le modèle n'est pas T5).
    T5_PREFIX: str = "summarize: "

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------
    MAX_INPUT_LENGTH: int = 512
    MAX_TARGET_LENGTH: int = 128

    # ------------------------------------------------------------------
    # Entraînement
    # ------------------------------------------------------------------
    BATCH_SIZE: int = 4
    GRADIENT_ACCUMULATION_STEPS: int = 4
    LEARNING_RATE: float = 2e-5
    EPOCHS: int = 3
    WEIGHT_DECAY: float = 0.01
    WARMUP_STEPS: int = 100
    FP16: bool = True  # Mixed precision (accélère l'entraînement sur GPU)

    # ------------------------------------------------------------------
    # Génération (beam search)
    # ------------------------------------------------------------------
    NUM_BEAMS: int = 4
    LENGTH_PENALTY: float = 2.0
    NO_REPEAT_NGRAM_SIZE: int = 3

    # ------------------------------------------------------------------
    # Chemins / reproductibilité
    # ------------------------------------------------------------------
    OUTPUT_DIR: str = "./bart-cnn-summarizer"
    LOGGING_DIR: str = "./logs"
    SEED: int = 42

    # ------------------------------------------------------------------
    # Hébergement du modèle fine-tuné (Hugging Face Hub)
    # ------------------------------------------------------------------
    # Le dossier OUTPUT_DIR n'est pas versionné (trop volumineux pour Git).
    # Pour qu'un déploiement distant (Streamlit Cloud, etc.) puisse charger
    # le modèle fine-tuné, celui-ci est aussi publié sur le Hub HF ; app.py
    # l'utilise en secours si OUTPUT_DIR est absent localement.
    FINETUNED_HUB_REPO_ID: str = "Josephhene212/bart-cnn-summarizer-demo"


config = Config()
