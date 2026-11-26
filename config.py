"""
config.py — Configuration centralisée de l'application.

Ce fichier regroupe tous les réglages importants au même endroit :
- le chargement sécurisé de la clé API depuis le fichier .env
- le nom du modèle Gemini (à un seul endroit pour pouvoir le changer facilement)
- les paramètres du modèle d'embeddings local, de ChromaDB et du découpage (chunking)
"""

import os
from dotenv import load_dotenv

# Charge automatiquement les variables définies dans le fichier ".env"
# (s'il existe à la racine du projet) dans os.environ.
load_dotenv()

# ---------------------------------------------------------------------------
# 1. CONFIGURATION DU MODÈLE DE LANGAGE (LLM - Gemini)
# ---------------------------------------------------------------------------
# Clé API lue depuis l'environnement : elle ne doit JAMAIS être écrite en dur ici.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

# Nom du modèle Gemini utilisé par l'application.
# Modifiez UNIQUEMENT cette ligne si vous souhaitez tester un autre modèle Gemini.
GEMINI_MODEL = "gemini-4-hydrogen"

# ---------------------------------------------------------------------------
# 2. CONFIGURATION DES EMBEDDINGS LOCAUX
# ---------------------------------------------------------------------------
# Modèle multilingue gratuit et léger (~470 Mo), performant en français, arabe et anglais.
# Il s'exécute 100 % en local sur votre ordinateur (aucune donnée envoyée pour les vecteurs).
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# ---------------------------------------------------------------------------
# 3. CONFIGURATION DE LA BASE VECTORIELLE LOCALE (ChromaDB)
# ---------------------------------------------------------------------------
# Dossier sur votre disque dur où les cours indexés seront sauvegardés entre deux sessions.
CHROMA_DIR = "./chroma_db"

# Nom de la collection (équivalent d'une "table") dans ChromaDB.
COLLECTION_NAME = "cours_rag"

# ---------------------------------------------------------------------------
# 4. PARAMÈTRES DU DÉCOUPAGE (CHUNKING) ET DE LA RECHERCHE (RAG)
# ---------------------------------------------------------------------------
# Taille maximale d'un morceau de texte en caractères.
CHUNK_SIZE = 700

# Nombre de caractères conservés en commun entre deux morceaux consécutifs (chevauchement)
# pour éviter de couper une phrase ou une idée importante en plein milieu.
CHUNK_OVERLAP = 120

# Nombre maximal d'extraits retrouvés dans ChromaDB pour répondre à une question.
TOP_K = 5

# Seuil minimal de similarité cosinus (entre 0 et 1) pour retenir un extrait.
# Note pédagogique : le modèle E5 produit généralement des scores entre 0.65 et 0.92.
MIN_SIMILARITY = 0.35
