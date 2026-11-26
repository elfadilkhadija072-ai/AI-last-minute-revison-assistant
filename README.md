# 🎓 Assistant de révision intelligent (RAG)

Une application web **100 % gratuite, modulaire et sans LangChain** pour réviser vos cours PDF en posant des questions en **français**, **arabe (العربية)** ou **anglais**.

L'assistant répond **uniquement à partir de vos documents** et cite systématiquement le **nom du fichier** et le **numéro de page**. Si l'information n'est pas dans vos cours, il vous le dit au lieu d'inventer.

---

## 🧠 Comment fonctionne ce RAG ? (Les 5 briques)

1. **`extract_text(pdf)`** (`rag/pdf_reader.py`) : lit chaque page de vos PDF avec **PyMuPDF** et garde le numéro de page.
2. **`chunk(text)`** (`rag/chunker.py`) : découpe le texte en petits morceaux avec un léger chevauchement pour ne pas couper les idées.
3. **`embed(chunks)`** (`rag/embedder.py`) : transforme chaque morceau en vecteur numérique en local grâce au modèle multilingue `intfloat/multilingual-e5-small`.
4. **`search(question)`** (`rag/vector_store.py`) : stocke les vecteurs sur disque avec **ChromaDB** (`./chroma_db`) et retrouve les passages les plus proches de votre question.
5. **`ask_llm(question, contexte)`** (`rag/llm.py`) : envoie la question et les passages trouvés à **Gemini** (Google AI Studio).

---

## 🔑 Obtenir une clé API Gemini gratuite

1. Rendez-vous sur [Google AI Studio](https://aistudio.google.com/).
2. Connectez-vous avec votre compte Google et cliquez sur **Create API key**.
3. Copiez le fichier `.env.example` en `.env` à la racine du projet :
   ```bat
   copy .env.example .env
   ```
4. Ouvrez `.env` et remplacez `VOTRE_CLE_API_GEMINI_ICI` par votre clé.

> **Important :** ne partagez jamais votre fichier `.env` (il est déjà ignoré par `.gitignore`).

---

## 💻 Installation et lancement sur Windows (PowerShell ou Invite de commandes)

Prérequis : **Python 3.10 à 3.12** installé sur Windows.

```bat
:: 1. Créer un environnement virtuel isolé
python -m venv venv

:: 2. Activer l'environnement virtuel
venv\Scripts\activate

:: 3. Installer les bibliothèques nécessaires
pip install -r requirements.txt

:: 4. Copier le fichier d'environnement et ajouter votre clé Gemini dans .env
copy .env.example .env

:: 5. Lancer l'application web Streamlit
streamlit run app.py
```

Au tout premier lancement, `sentence-transformers` téléchargera automatiquement le modèle `intfloat/multilingual-e5-small` (~470 Mo) puis le gardera en cache sur votre PC.

---

## 🔄 Comment changer de modèle LLM plus tard ?

- Pour changer de **modèle Gemini** : modifiez uniquement la ligne `GEMINI_MODEL = "..."` dans `config.py`.
- Pour passer à un **autre fournisseur** (ex. Ollama en local, Mistral, OpenAI) : modifiez uniquement la fonction `ask_llm(question, contexte)` dans `rag/llm.py`. Le reste du code reste intact !
