"""
app.py — Interface web Streamlit de l'Assistant de révision intelligent (RAG).

Ce fichier orchestre simplement les 5 briques du dossier `rag/` :
1. Indexation des PDF : extract_text() -> chunk() -> embed() -> add_chunks()
2. Question/Réponse   : search() -> ask_llm()

Aucune logique complexe d'IA n'est cachée ici : tout est délégué aux fonctions modulaires.
"""

import os
from dotenv import load_dotenv
import streamlit as st

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    GEMINI_MODEL,
    TOP_K,
)
from rag import (
    add_chunks,
    ask_llm,
    chunk,
    clear_database,
    embed,
    extract_text,
    get_embedding_model,
    get_total_chunks,
    list_indexed_sources,
    search,
)

# Charge les variables du fichier .env au démarrage de l'interface
load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Configuration générale de la page Streamlit
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Assistant de révision intelligent (RAG)",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource(show_spinner="Chargement du modèle d'embeddings multilingue (1re fois)...")
def charger_modele_en_cache():
    """
    Met en cache le modèle sentence-transformers dans Streamlit pour éviter
    de le recharger à chaque clic ou à chaque question posée.
    """
    return get_embedding_model()


def _extraire_sources_uniques(extraits: list[dict]) -> list[str]:
    """
    Construit une liste triée et sans doublon des sources (fichier + page)
    à partir des extraits retrouvés par search().
    """
    vues = set()
    sources_formatees = []
    for extrait in extraits:
        cle = (extrait["source"], extrait["page"])
        if cle not in vues:
            vues.add(cle)
            sources_formatees.append(f"{extrait['source']} — page {extrait['page']}")
    return sources_formatees


def _afficher_bloc_pedagogique(extraits: list[dict]) -> None:
    """
    Affiche les sources citées et un panneau dépliable permettant à l'étudiant
    de voir exactement quels extraits ChromaDB a retrouvés et avec quel score.
    """
    if not extraits:
        return

    sources = _extraire_sources_uniques(extraits)
    st.caption("📚 **Sources consultées :** " + " · ".join(sources))

    with st.expander("🔍 Comprendre la réponse : voir les extraits retrouvés et leurs scores"):
        st.caption(
            "Voici les passages les plus proches de votre question retrouvés dans ChromaDB "
            "et transmis à Gemini pour rédiger la réponse :"
        )
        for index, extrait in enumerate(extraits, start=1):
            score_pourcent = round(extrait["score"] * 100, 1)
            st.markdown(
                f"**Extrait {index}** — `{extrait['source']}` (page **{extrait['page']}**) "
                f"| Similarité : **{score_pourcent} %**"
            )
            st.text(extrait["text"])
            if index < len(extraits):
                st.divider()


# ---------------------------------------------------------------------------
# Initialisation de l'historique de conversation dans la session Streamlit
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# BARRE LATÉRALE : Import des PDF, état de la base et repères pédagogiques
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📂 Mes cours en PDF")

    fichiers_uploades = st.file_uploader(
        "Ajoutez un ou plusieurs fichiers PDF",
        type=["pdf"],
        accept_multiple_files=True,
        help="Vos PDF restent stockés localement sur votre ordinateur dans ChromaDB.",
    )

    sources_existantes = list_indexed_sources()

    if st.button("📥 Indexer les PDF", type="primary", use_container_width=True):
        if not fichiers_uploades:
            st.warning("Veuillez d'abord sélectionner au moins un fichier PDF.")
        else:
            # S'assure que le modèle d'embedding local est prêt
            charger_modele_en_cache()

            barre_progression = st.progress(0.0, text="Démarrage de l'indexation...")
            total_fichiers = len(fichiers_uploades)
            total_morceaux_ajoutes = 0
            fichiers_ignores = []

            for idx, fichier in enumerate(fichiers_uploades):
                barre_progression.progress(
                    idx / total_fichiers,
                    text=f"Lecture de {fichier.name}...",
                )

                # Étape 1 : Extraction du texte page par page (PyMuPDF)
                pages = extract_text(fichier)
                if not pages:
                    fichiers_ignores.append(fichier.name)
                    continue

                # Étape 2 : Découpage en morceaux avec chevauchement
                morceaux = chunk(pages)

                # Étape 3 : Calcul des embeddings locaux (préfixe "passage: ")
                vecteurs = embed(morceaux, prefix="passage: ")

                # Étape 4 : Sauvegarde persistante dans ChromaDB
                nb_ajoutes = add_chunks(morceaux, vecteurs)
                total_morceaux_ajoutes += nb_ajoutes

            barre_progression.progress(1.0, text="Indexation terminée !")

            if total_morceaux_ajoutes > 0:
                st.success(
                    f"✅ {total_morceaux_ajoutes} morceaux indexés et sauvegardés dans ChromaDB."
                )
            if fichiers_ignores:
                st.warning(
                    "Aucun texte lisible trouvé dans : "
                    + ", ".join(fichiers_ignores)
                    + " (PDF scanné en image ?)"
                )

            # Rafraîchit la liste des cours affichée ci-dessous
            sources_existantes = list_indexed_sources()

    st.divider()

    # Affichage des cours sauvegardés sur le disque
    st.subheader("💾 Cours enregistrés sur disque")
    total_morceaux_base = get_total_chunks()

    if sources_existantes:
        st.caption(f"Total en base : **{total_morceaux_base}** morceaux")
        for nom_fichier, nb_chunks in sources_existantes.items():
            st.markdown(f"- 📄 `{nom_fichier}` ({nb_chunks} morceaux)")
    else:
        st.info("Aucun cours indexé pour l'instant.")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Vider la base", use_container_width=True, disabled=not sources_existantes):
            clear_database()
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("🧹 Effacer chat", use_container_width=True, disabled=not st.session_state.messages):
            st.session_state.messages = []
            st.rerun()

    st.divider()

    # Encart pédagogique résumant la configuration active
    with st.expander("⚙️ Configuration active (pour comprendre)"):
        st.markdown(
            f"""
- **Modèle LLM** : `{GEMINI_MODEL}` *(défini dans `config.py`)*
- **Embeddings locaux** : `{EMBEDDING_MODEL}`
- **Taille des morceaux** : `{CHUNK_SIZE}` car. *(chevauchement `{CHUNK_OVERLAP}`)*
- **Extraits par question (Top-K)** : `{TOP_K}`
- **Langues supportées** : Français, العربية, English
            """
        )


# ---------------------------------------------------------------------------
# ZONE PRINCIPALE : En-tête et chat multilingue
# ---------------------------------------------------------------------------
st.title("🎓 Assistant de révision intelligent")
st.caption(
    "Posez vos questions en **français**, **arabe (العربية)** ou **anglais**. "
    "Les réponses proviennent uniquement de vos PDF avec citation des sources."
)

# Vérification discrète de la présence du fichier .env / clé API
cle_api_presente = os.getenv("GEMINI_API_KEY", "").strip()
if not cle_api_presente or cle_api_presente == "VOTRE_CLE_API_GEMINI_ICI":
    st.warning(
        "⚠️ La variable `GEMINI_API_KEY` n'est pas encore configurée dans votre fichier `.env`. "
        "Copiez `.env.example` en `.env` et ajoutez votre clé gratuite Google AI Studio avant de poser une question."
    )

# Message d'accueil si la base est vide
if get_total_chunks() == 0:
    st.info(
        "👈 Commencez par importer un ou plusieurs cours en PDF dans la barre latérale à gauche, "
        "puis cliquez sur **Indexer les PDF**."
    )

# Réaffichage de tout l'historique de conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("extraits"):
            _afficher_bloc_pedagogique(message["extraits"])

# Zone de saisie de la question
question_utilisateur = st.chat_input(
    "Posez une question sur vos cours (FR / العربية / EN)..."
)

if question_utilisateur:
    # 1. Affiche et enregistre le message de l'étudiant
    st.session_state.messages.append(
        {"role": "user", "content": question_utilisateur}
    )
    with st.chat_message("user"):
        st.markdown(question_utilisateur)

    # 2. Recherche sémantique + génération de la réponse par Gemini
    with st.chat_message("assistant"):
        if get_total_chunks() == 0:
            reponse = (
                "Votre base de cours est vide pour le moment. "
                "Importez d'abord au moins un PDF dans la barre latérale à gauche."
            )
            extraits_trouves = []
        else:
            charger_modele_en_cache()

            with st.spinner("🔎 Recherche des passages pertinents et rédaction de la réponse..."):
                # Étape 4 du RAG : recherche des extraits proches dans ChromaDB
                extraits_trouves = search(question_utilisateur, top_k=TOP_K)

                # Étape 5 du RAG : appel à Gemini uniquement avec ces extraits
                reponse = ask_llm(question_utilisateur, extraits_trouves)

        st.markdown(reponse)
        if extraits_trouves:
            _afficher_bloc_pedagogique(extraits_trouves)

    # 3. Sauvegarde la réponse et les extraits associés dans la session
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reponse,
            "extraits": extraits_trouves,
        }
    )
