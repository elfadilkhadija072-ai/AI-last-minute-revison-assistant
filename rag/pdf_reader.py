"""
rag/pdf_reader.py — Brique 1 : Extraction du texte des fichiers PDF.

Utilise la bibliothèque PyMuPDF (importée sous le nom historique "fitz")
pour lire chaque page d'un PDF et conserver son numéro de page exact.
"""

from pathlib import Path
import re
import fitz  # PyMuPDF


def _nettoyer_texte(texte: str) -> str:
    """
    Nettoie légèrement le texte extrait d'une page PDF :
    - remplace les retours à la ligne multiples ou espaces répétés
    - supprime les espaces inutiles au début et à la fin.
    """
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"\n{3,}", "\n\n", texte)
    return texte.strip()


def extract_text(pdf) -> list[dict]:
    """
    Extrait le texte d'un fichier PDF page par page.

    Paramètre :
        pdf : soit un fichier uploadé par Streamlit (objet avec .name et .getvalue()),
              soit un chemin vers un fichier PDF local (str ou Path).

    Retour :
        Une liste de dictionnaires, un par page non vide :
        [
            {"source": "mon_cours.pdf", "page": 1, "text": "Contenu de la page 1..."},
            {"source": "mon_cours.pdf", "page": 2, "text": "Contenu de la page 2..."},
        ]
    """
    pages_extraites = []

    # Cas 1 : l'entrée est un chemin de fichier sur le disque (str ou Path)
    if isinstance(pdf, (str, Path)):
        chemin = Path(pdf)
        nom_fichier = chemin.name
        document = fitz.open(chemin)
    # Cas 2 : l'entrée est un fichier envoyé depuis l'interface web Streamlit
    else:
        nom_fichier = getattr(pdf, "name", "document.pdf")
        contenu_binaire = pdf.getvalue() if hasattr(pdf, "getvalue") else pdf.read()
        document = fitz.open(stream=contenu_binaire, filetype="pdf")

    # Le bloc "with" garantit que le PDF est proprement fermé après lecture
    with document:
        # On parcourt chaque page en commençant la numérotation à 1 (lisible pour l'humain)
        for numero_page, page in enumerate(document, start=1):
            texte_brut = page.get_text("text")
            texte_propre = _nettoyer_texte(texte_brut)

            # On ignore les pages totalement vides (ex. page blanche ou image sans texte)
            if texte_propre:
                pages_extraites.append(
                    {
                        "source": nom_fichier,
                        "page": numero_page,
                        "text": texte_propre,
                    }
                )

    return pages_extraites
