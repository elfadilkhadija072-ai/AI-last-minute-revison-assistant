"""
rag/chunker.py — Brique 2 : Découpage du texte en morceaux (chunks).

Pourquoi découper le texte ?
1. Un PDF entier est trop long pour être comparé efficacement à une question précise.
2. En découpant en petits morceaux (~700 caractères), la recherche retrouve exactement
   le paragraphe pertinent, avec son numéro de page d'origine.
3. Le léger chevauchement (overlap) évite de couper une phrase clé entre deux morceaux.
"""

from config import CHUNK_OVERLAP, CHUNK_SIZE


def _decouper_chaine(chaine: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Découpe une simple chaîne de caractères en morceaux avec chevauchement,
    en essayant de ne pas couper un mot en deux.
    """
    chaine = chaine.strip()
    if not chaine:
        return []

    if len(chaine) <= chunk_size:
        return [chaine]

    morceaux = []
    debut = 0
    longueur = len(chaine)

    while debut < longueur:
        fin = min(debut + chunk_size, longueur)

        # Si on n'est pas encore à la fin du texte, on cherche un espace proche
        # pour couper proprement entre deux mots plutôt qu'au milieu d'un mot.
        if fin < longueur:
            dernier_espace = chaine.rfind(" ", debut + chunk_size // 2, fin)
            if dernier_espace != -1:
                fin = dernier_espace

        morceau = chaine[debut:fin].strip()
        if morceau:
            morceaux.append(morceau)

        # Si on a atteint la fin du texte, on arrête la boucle
        if fin >= longueur:
            break

        # On recule de "overlap" caractères pour créer le chevauchement avec le morceau suivant
        prochain_debut = fin - overlap
        # Sécurité pour toujours avancer d'au moins 1 caractère et éviter une boucle infinie
        debut = max(prochain_debut, debut + 1)

    return morceaux


def chunk(
    text,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    Découpe un texte (ou la liste de pages issue de extract_text) en morceaux.

    Paramètres :
        text       : soit la liste de pages retournée par extract_text(pdf),
                     soit une simple chaîne de caractères (str).
        chunk_size : taille maximale d'un morceau en caractères.
        overlap    : nombre de caractères partagés entre deux morceaux voisins.

    Retour :
        Une liste de dictionnaires prêts pour l'embedding et le stockage :
        [
            {
                "id": "cours.pdf::p1::c0",
                "text": "Extrait de texte...",
                "source": "cours.pdf",
                "page": 1,
                "chunk_index": 0,
            },
            ...
        ]
    """
    if overlap >= chunk_size:
        raise ValueError("Le chevauchement (overlap) doit être inférieur à chunk_size.")

    # Si l'utilisateur passe directement une chaîne simple, on la convertit au même format
    if isinstance(text, str):
        pages = [{"source": "texte_libre", "page": 1, "text": text}]
    else:
        pages = text

    tous_les_morceaux = []

    for page_info in pages:
        source = page_info.get("source", "document.pdf")
        numero_page = page_info.get("page", 1)
        contenu_page = page_info.get("text", "")

        segments = _decouper_chaine(contenu_page, chunk_size=chunk_size, overlap=overlap)

        for idx, segment in enumerate(segments):
            # Identifiant unique et reproductible pour éviter les doublons dans ChromaDB
            chunk_id = f"{source}::p{numero_page}::c{idx}"
            tous_les_morceaux.append(
                {
                    "id": chunk_id,
                    "text": segment,
                    "source": source,
                    "page": numero_page,
                    "chunk_index": idx,
                }
            )

    return tous_les_morceaux
