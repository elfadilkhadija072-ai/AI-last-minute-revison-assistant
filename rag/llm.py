"""
rag/llm.py — Brique 5 : Génération de la réponse avec Gemini.

ARCHITECTURE MODULAIRE :
C'est le SEUL fichier du projet qui connaît le fournisseur de LLM (ici Google Gemini).
Si vous souhaitez un jour utiliser un autre LLM (Ollama en local, Mistral, OpenAI, etc.),
il vous suffira de modifier uniquement la fonction ask_llm(question, contexte) ci-dessous,
sans rien changer dans le reste de l'application !
"""

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from config import GEMINI_MODEL

# Instructions système strictes pour garantir un vrai comportement RAG sans invention.
INSTRUCTIONS_SYSTEME = """Tu es un assistant de révision pédagogique pour un étudiant.
Tu dois répondre UNIQUEMENT à partir des extraits de cours fournis dans le CONTEXTE.

RÈGLES STRICTES :
1. N'invente JAMAIS d'information et n'utilise pas tes connaissances générales si elles ne figurent pas dans le contexte fourni.
2. Si les extraits ne permettent pas de répondre à la question, dis-le clairement et honnêtement dans la langue de la question (ex. : "Je ne trouve pas cette information dans vos documents de cours.").
3. Réponds toujours dans la MÊME LANGUE que la question de l'étudiant (français, arabe ou anglais), même si les extraits sont rédigés dans une autre langue.
4. Cite systématiquement tes sources entre crochets avec le nom du fichier et le numéro de page, par exemple : [nom_du_fichier.pdf, page 3].
5. Sois clair, structuré et pédagogique pour aider l'étudiant à réviser.
"""


def _formater_contexte(contexte) -> str:
    """
    Transforme la liste d'extraits issue de search(question) en texte lisible pour le LLM.
    Accepte aussi directement une chaîne de caractères si la fonction est appelée en test.
    """
    if isinstance(contexte, str):
        return contexte.strip()

    blocs = []
    for idx, extrait in enumerate(contexte, start=1):
        source = extrait.get("source", "Document")
        page = extrait.get("page", "?")
        texte = extrait.get("text", "")
        blocs.append(
            f"--- Extrait {idx} [Source: {source} | Page: {page}] ---\n{texte}"
        )
    return "\n\n".join(blocs)


def ask_llm(question: str, contexte) -> str:
    """
    Envoie la question et les extraits retrouvés au modèle Gemini et renvoie sa réponse.

    Paramètres :
        question : la question posée par l'étudiant.
        contexte : les extraits pertinents retournés par search(question) (list[dict] ou str).

    Retour :
        La réponse rédigée par le LLM avec citation des sources.
    """
    # On recharge .env au cas où l'utilisateur vient de créer/modifier son fichier .env
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key or api_key == "VOTRE_CLE_API_GEMINI_ICI":
        return (
            "⚠️ Clé API Gemini introuvable ou non configurée. "
            "Créez un fichier `.env` à la racine du projet (en copiant `.env.example`) "
            "et renseignez votre vraie clé `GEMINI_API_KEY`."
        )

    contexte_texte = _formater_contexte(contexte)

    # Si aucun morceau n'a été trouvé dans les documents, on évite d'appeler le LLM inutilement
    if not contexte_texte:
        return (
            "Je n'ai trouvé aucun passage correspondant à votre question dans les PDF "
            "actuellement indexés. Vérifiez que le sujet est bien présent dans vos cours "
            "ou importez le document concerné."
        )

    prompt_utilisateur = (
        f"CONTEXTE (extraits de cours) :\n{contexte_texte}\n\n"
        f"QUESTION DE L'ÉTUDIANT :\n{question}\n\n"
        "Réponds en respectant strictement les règles ci-dessus."
    )

    try:
        # Initialisation du client officiel Google GenAI
        client = genai.Client(api_key=api_key)

        # Appel du modèle défini à un seul endroit dans config.py
        reponse = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt_utilisateur,
            config=types.GenerateContentConfig(
                system_instruction=INSTRUCTIONS_SYSTEME,
            ),
        )

        if reponse and reponse.text:
            return reponse.text.strip()

        return "Le modèle n'a renvoyé aucune réponse exploitable."

    except Exception as erreur:
        return (
            f"❌ Erreur lors de l'appel à l'API Gemini ({GEMINI_MODEL}) : {erreur}\n\n"
            "Vérifiez votre connexion internet, la validité de votre clé dans `.env` "
            "ou le nom du modèle dans `config.py`."
        )
