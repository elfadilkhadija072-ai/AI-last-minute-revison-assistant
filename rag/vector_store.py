"""
rag/vector_store.py — Brique 4 : Stockage local et recherche sémantique avec ChromaDB.

ChromaDB joue le rôle de "bibliothèque intelligente" sauvegardée sur votre disque dur
dans le dossier ./chroma_db :
- Elle mémorise chaque morceau de texte, son vecteur (embedding) et sa source (fichier + page).
- Quand vous posez une question, la fonction search(question) retrouve les morceaux
  dont le vecteur est le plus proche de celui de votre question.
"""

import chromadb
from config import CHROMA_DIR, COLLECTION_NAME, MIN_SIMILARITY, TOP_K
from rag.embedder import embed


def _get_collection():
    """
    Ouvre la base ChromaDB persistante sur disque et récupère (ou crée) la collection.
    On configure l'espace vectoriel sur "cosine" (similarité cosinus).
    """
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[dict], embeddings: list[list[float]]) -> int:
    """
    Enregistre les morceaux et leurs embeddings dans ChromaDB.

    Utilise `upsert` pour mettre à jour proprement un fichier s'il est ré-importé,
    sans créer d'erreur de doublon.

    Retour :
        Le nombre de morceaux enregistrés.
    """
    if not chunks or not embeddings:
        return 0

    collection = _get_collection()

    # ChromaDB accepte les insertions par lots (batchs) pour rester fluide sur de gros PDF
    taille_lot = 100
    for i in range(0, len(chunks), taille_lot):
        lot_chunks = chunks[i : i + taille_lot]
        lot_embeddings = embeddings[i : i + taille_lot]

        collection.upsert(
            ids=[c["id"] for c in lot_chunks],
            documents=[c["text"] for c in lot_chunks],
            embeddings=lot_embeddings,
            metadatas=[
                {
                    "source": c["source"],
                    "page": int(c["page"]),
                    "chunk_index": int(c["chunk_index"]),
                }
                for c in lot_chunks
            ],
        )

    return len(chunks)


def search(question: str, top_k: int = TOP_K) -> list[dict]:
    """
    Retrouve les morceaux de cours les plus proches sémantiquement de la question.

    Paramètres :
        question : la question posée par l'étudiant (en français, arabe ou anglais).
        top_k    : nombre maximum d'extraits à renvoyer.

    Retour :
        Liste triée du plus pertinent au moins pertinent :
        [
            {
                "text": "Contenu de l'extrait...",
                "source": "cours_ia.pdf",
                "page": 4,
                "score": 0.84,
            },
            ...
        ]
    """
    question = question.strip()
    if not question:
        return []

    collection = _get_collection()
    total_enregistre = collection.count()
    if total_enregistre == 0:
        return []

    # On calcule l'embedding de la question avec le préfixe "query: " exigé par E5
    vecteur_question = embed([question], prefix="query: ")[0]

    resultats = collection.query(
        query_embeddings=[vecteur_question],
        n_results=min(top_k, total_enregistre),
        include=["documents", "metadatas", "distances"],
    )

    documents = resultats.get("documents", [[]])[0]
    metadatas = resultats.get("metadatas", [[]])[0]
    distances = resultats.get("distances", [[]])[0]

    extraits_pertinents = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        # En distance cosinus ChromaDB : 0 = identique, 1 = orthogonal.
        # La similarité vaut donc (1 - distance), bornée entre 0 et 1.
        similarite = round(max(0.0, 1.0 - float(dist)), 4)

        if similarite >= MIN_SIMILARITY:
            extraits_pertinents.append(
                {
                    "text": doc,
                    "source": meta.get("source", "Inconnu"),
                    "page": int(meta.get("page", 1)),
                    "score": similarite,
                }
            )

    return extraits_pertinents


def list_indexed_sources() -> dict[str, int]:
    """
    Renvoie un dictionnaire {nom_du_fichier: nombre_de_morceaux} pour afficher
    les cours déjà enregistrés sur disque dans l'interface.
    """
    collection = _get_collection()
    if collection.count() == 0:
        return {}

    donnees = collection.get(include=["metadatas"])
    compteur: dict[str, int] = {}
    for meta in donnees.get("metadatas", []):
        source = meta.get("source", "Inconnu")
        compteur[source] = compteur.get(source, 0) + 1

    return dict(sorted(compteur.items()))


def get_total_chunks() -> int:
    """Retourne le nombre total de morceaux stockés dans la base ChromaDB."""
    return _get_collection().count()


def clear_database() -> None:
    """
    Vide complètement la base vectorielle locale en supprimant puis recréant la collection.
    """
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        # Si la collection n'existe pas encore, il n'y a rien à supprimer
        pass
    client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
