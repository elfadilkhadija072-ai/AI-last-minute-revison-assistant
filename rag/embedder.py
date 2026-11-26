"""
rag/embedder.py — Brique 3 : Calcul des embeddings en local.

Un "embedding" est une liste de nombres (un vecteur) qui représente le SENS d'un texte.
Deux phrases qui parlent de la même idée (même dans des langues différentes, par exemple
une question en arabe ou en anglais sur un cours en français) auront des vecteurs proches.

Particularité importante du modèle intfloat/multilingual-e5-small :
- Les textes de cours doivent commencer par "passage: "
- Les questions posées par l'utilisateur doivent commencer par "query: "
"""

from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

# Variable globale simple pour ne charger le modèle en mémoire qu'une seule fois
_MODELE_CACHE = None


def get_embedding_model() -> SentenceTransformer:
    """
    Charge le modèle sentence-transformers en mémoire (une seule fois) et le renvoie.
    Au tout premier lancement, le modèle est téléchargé depuis Hugging Face puis mis en cache.
    """
    global _MODELE_CACHE
    if _MODELE_CACHE is None:
        _MODELE_CACHE = SentenceTransformer(EMBEDDING_MODEL)
    return _MODELE_CACHE


def embed(chunks, prefix: str = "passage: ") -> list[list[float]]:
    """
    Calcule les vecteurs (embeddings) pour une liste de morceaux ou de textes.

    Paramètres :
        chunks : liste de chaînes de caractères (list[str])
                 OU liste de dictionnaires contenant la clé "text" (sortie de chunk()).
        prefix : préfixe attendu par les modèles E5 :
                 - "passage: " pour les extraits de cours à indexer
                 - "query: " pour la question de l'utilisateur

    Retour :
        Une liste de vecteurs (chaque vecteur est une liste de 384 nombres flottants).
    """
    if not chunks:
        return []

    # On récupère le texte brut que l'entrée soit une liste de dicts ou une liste de str
    textes_bruts = [
        item["text"] if isinstance(item, dict) else str(item) for item in chunks
    ]

    # On ajoute le préfixe E5 s'il n'est pas déjà présent
    textes_prefixes = [
        texte if texte.startswith(prefix) else f"{prefix}{texte}"
        for texte in textes_bruts
    ]

    modele = get_embedding_model()

    # normalize_embeddings=True ramène chaque vecteur à une longueur de 1,
    # ce qui rend la mesure de distance cosinus très précise et rapide.
    vecteurs = modele.encode(
        textes_prefixes,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # On convertit le tableau NumPy en listes Python classiques attendues par ChromaDB
    return vecteurs.tolist()
