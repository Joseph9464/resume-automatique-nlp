"""
app.py
======
Interface web Streamlit pour la génération automatique de résumés
abstractifs d'articles (démo du modèle fine-tuné sur CNN/DailyMail).

Lancement :
    streamlit run app.py
"""

from __future__ import annotations

import os

import streamlit as st
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from config import config

st.set_page_config(
    page_title="Résumé automatique d'articles",
    page_icon="📰",
    layout="centered",
)

EXAMPLE_ARTICLES: dict[str, str] = {
    "Football (exemple court)": (
        "Arsene Wenger admits he is concerned Theo Walcott's confidence is "
        "plummeting after his struggles with England this week. The Arsenal "
        "manager will have a heart-to-heart chat with the forward ahead of "
        "Saturday's crunch top-four clash against Liverpool. Walcott was "
        "hauled off after 55 minutes of England's 1-1 draw in Italy on "
        "Tuesday night. It was the latest disappointment in a difficult "
        "season for the 26-year-old, who has struggled for game time since "
        "returning from a long-term lay-off due to a serious knee injury."
    ),
    "Technologie (exemple court)": (
        "Apple unveiled its latest iPhone on Tuesday, featuring a redesigned "
        "camera system and a faster processor. The company said the new "
        "device would go on sale next month, starting at $999. Analysts "
        "expect strong demand despite a challenging economic climate, "
        "pointing to Apple's loyal customer base and steady upgrade cycle. "
        "Shares of the company rose slightly in after-hours trading "
        "following the announcement."
    ),
}


@st.cache_resource(show_spinner="Chargement du modèle...")
def load_model_and_tokenizer(
    model_dir: str,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, str]:
    """Charge le modèle et le tokenizer une seule fois (mis en cache par Streamlit)."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return model, tokenizer, device


def generate(
    text: str,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    num_beams: int,
    max_length: int,
) -> str:
    """Génère un résumé abstractif via beam search, avec paramètres ajustables."""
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
        max_length=max_length,
        num_beams=num_beams,
        length_penalty=config.LENGTH_PENALTY,
        no_repeat_ngram_size=config.NO_REPEAT_NGRAM_SIZE,
        early_stopping=True,
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def main() -> None:
    st.title("📰 Résumé automatique d'articles")
    st.caption(
        "Génération abstractive via un modèle Transformer seq2seq "
        "(fine-tuné sur CNN/DailyMail avec Hugging Face Transformers)."
    )

    finetuned_local_available = os.path.isfile(os.path.join(config.OUTPUT_DIR, "config.json"))

    with st.sidebar:
        st.header("⚙️ Configuration")

        model_options = []
        if config.FINETUNED_HUB_REPO_ID:
            # Fonctionne aussi bien en local que sur un déploiement distant
            # (Streamlit Cloud, etc.) puisqu'il est téléchargé depuis le Hub.
            model_options.append("Modèle fine-tuné (Hugging Face Hub)")
        if finetuned_local_available:
            model_options.append("Modèle fine-tuné (local)")
        model_options.append("Modèle pré-entraîné (non fine-tuné)")

        model_choice = st.radio("Modèle à utiliser", options=model_options)
        if model_choice == "Modèle fine-tuné (Hugging Face Hub)":
            model_dir = config.FINETUNED_HUB_REPO_ID
        elif model_choice == "Modèle fine-tuné (local)":
            model_dir = config.OUTPUT_DIR
        else:
            model_dir = config.MODEL_NAME

        st.divider()
        num_beams = st.slider("Nombre de beams (beam search)", 1, 8, config.NUM_BEAMS)
        max_length = st.slider(
            "Longueur max du résumé (tokens)", 32, 256, config.MAX_TARGET_LENGTH, step=16
        )

    try:
        model, tokenizer, device = load_model_and_tokenizer(model_dir)
    except Exception as exc:  # noqa: BLE001 - erreurs de chargement variées (réseau, disque, format)
        st.error(f"Impossible de charger le modèle depuis `{model_dir}` : {exc}")
        st.stop()

    st.info(f"**Device** : `{device}` — **Modèle chargé** : `{model_dir}`")

    st.subheader("Exemples rapides")
    example_cols = st.columns(len(EXAMPLE_ARTICLES))
    for col, (label, text) in zip(example_cols, EXAMPLE_ARTICLES.items()):
        if col.button(label, use_container_width=True):
            st.session_state["article_input"] = text

    article = st.text_area(
        "Article à résumer",
        key="article_input",
        height=280,
        placeholder="Colle ici le texte de l'article à résumer...",
    )

    generate_clicked = st.button("✨ Générer le résumé", type="primary", use_container_width=True)

    if generate_clicked:
        if not article.strip():
            st.warning("Merci de coller un article avant de générer un résumé.")
        else:
            with st.spinner("Génération du résumé en cours..."):
                summary = generate(article, model, tokenizer, device, num_beams, max_length)

            st.subheader("Résumé généré")
            st.success(summary)

            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Mots article", len(article.split()))
            col_b.metric("Mots résumé", len(summary.split()))
            ratio = round(100 * len(summary.split()) / max(len(article.split()), 1), 1)
            col_c.metric("Taux de compression", f"{ratio} %")


if __name__ == "__main__":
    main()
