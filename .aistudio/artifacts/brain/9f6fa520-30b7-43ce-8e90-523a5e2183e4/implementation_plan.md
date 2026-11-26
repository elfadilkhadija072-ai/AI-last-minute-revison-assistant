# Assistant de révision intelligent (RAG)

Une application web pédagogique en Python et Streamlit permettant à un étudiant d'importer ses cours PDF, de poser des questions en français, arabe ou anglais, et d'obtenir des réponses strictement fondées sur ses documents avec citation précise des sources (fichier et page).

---

## Décisions confirmées et revue utilisateur

> [!IMPORTANT]
> Les choix suivants ont été validés lors de la phase de clarification et guident l'ensemble de l'architecture :

- **Persistance des cours** : Sauvegarde locale sur disque avec ChromaDB afin de conserver les cours indexés entre deux lancements, accompagnée d'un bouton permettant de vider la base à tout moment.
- **Transparence pédagogique** : Interface incluant un panneau déroulant sous chaque réponse pour inspecter les extraits exacts retrouvés, leur page d'origine et leur score de similarité.
- **Langue de l'interface et du chat** : Interface entièrement en français, avec un chat et une recherche sémantique multilingues capables de traiter des questions et des cours en français, arabe et anglais.

---

## 1. Vue d'ensemble et concept

- **Ce que fait l'application** : Elle transforme un ensemble de supports de cours PDF en une base de connaissances locale interrogeable en langage naturel. Lorsqu'une question est posée, le système retrouve les passages les plus pertinents et demande à Gemini de formuler une réponse claire uniquement à partir de ces extraits, en refusant d'inventer si l'information est absente.
- **Public cible** : Étudiant débutant en IA souhaitant à la fois un outil de révision efficace et un code source limpide, modulaire et abondamment commenté en français pour comprendre chaque brique d'un pipeline RAG (*Retrieval-Augmented Generation*).
- **Valeur clé** : Architecture 100 % gratuite, sans framework opaque (zéro LangChain), où chaque étape du RAG correspond à une fonction Python isolée et réutilisable, et où le modèle Gemini est centralisé à un seul endroit.

---

## 2. Expérience utilisateur et design de l'interface

- **Parcours utilisateur** :
  1. **État initial (zéro document)** : Un message d'accueil explique simplement comment importer des cours dans la barre latérale gauche et affiche l'état de la base locale.
  2. **Import et indexation** : L'étudiant dépose un ou plusieurs PDF dans la barre latérale, puis clique sur *Indexer les documents*. Une barre de progression détaille les étapes en temps réel (extraction des pages, découpage en morceaux, calcul des vecteurs, enregistrement). La liste des fichiers déjà présents dans la base reste visible avec un bouton *Vider la base*.
  3. **Question et réponse** : L'étudiant tape sa question dans la zone de chat (en français, arabe ou anglais). L'assistant répond dans la langue de la question, cite les sources utilisées (`NomDuFichier.pdf — page X`) et propose un bloc dépliable *Voir les extraits utilisés* montrant le texte brut retrouvé et le score de pertinence.
  4. **Information absente** : Si aucun extrait ne dépasse le seuil de pertinence ou si le contexte ne contient pas la réponse, l'assistant indique explicitement que l'information ne figure pas dans les cours fournis.
- **Identité visuelle et lisibilité** :
  - Mise en page aérée en deux zones : barre latérale dédiée à la gestion des cours et aux indicateurs pédagogiques, zone principale consacrée à la conversation.
  - Typographie native Streamlit claire avec support automatique de l'affichage de droite à gauche (RTL) pour les passages ou questions en arabe, badges visuels pour les sources et encadrés d'état explicites.
- **Retours interactifs** : Indicateurs de chargement pendant le téléchargement unique du modèle d'embedding local, progression par document lors de l'indexation, alertes claires si la clé API `.env` est manquante ou invalide, et bouton de réinitialisation de l'historique de chat.

---

## 3. Décisions techniques clés et compromis

- **Embeddings multilingues locaux avec préfixes E5** :
  - *Approche choisie* : Chargement local de `intfloat/multilingual-e5-small` via `sentence-transformers` avec mise en cache Streamlit, en ajoutant automatiquement le préfixe `"passage: "` lors de l'indexation et `"query: "` lors de la recherche.
  - *Pourquoi* : Ce modèle léger (~470 Mo) gère nativement le français, l'arabe et l'anglais (y compris la recherche croisée entre langues) tout en restant 100 % gratuit et hors-ligne. Les préfixes sont indispensables à la qualité sémantique de la famille E5.
  - *Alternative écartée* : Calculer les embeddings via une API distante, ce qui consommerait du quota réseau et masquerait le fonctionnement des vecteurs.
- **Base vectorielle persistante avec métrique cosinus** :
  - *Approche choisie* : Utilisation du client persistant de ChromaDB configuré en distance cosinus (`hnsw:space: cosine`), stocké localement sur disque, avec détection des doublons par nom de fichier pour éviter de ré-indexer un même PDF par erreur.
  - *Pourquoi* : Conserve les cours d'une session à l'autre et fournit des scores de similarité faciles à interpréter pour l'étudiant (convertis en pourcentage de proximité).
- **Modèle Gemini centralisé et prompt anti-hallucination** :
  - *Approche choisie* : Utilisation du SDK officiel `google-genai` avec le modèle `gemini-4-hydrogen` défini dans une constante unique de configuration, appelé exclusivement depuis une seule fonction `ask_llm(question, contexte)`. La clé API est chargée depuis `.env` via `python-dotenv`.
  - *Pourquoi* : Changer de fournisseur ou de modèle plus tard ne nécessite de modifier qu'une seule constante ou une seule fonction, sans toucher au reste du pipeline.
- **Découpage avec chevauchement et métadonnées par page** :
  - *Approche choisie* : Extraction page par page avec PyMuPDF (`fitz`), suivie d'un découpage en morceaux d'environ 700 caractères avec un chevauchement de 120 caractères en préservant le nom du fichier et le numéro de page sur chaque morceau.
  - *Pourquoi* : Le chevauchement évite de couper une phrase ou une définition importante à la frontière entre deux morceaux, tout en gardant des extraits assez courts pour des citations précises.

---

## 4. Architecture technique et flux de données

### Diagramme d'architecture modulaire

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                       INTERFACE WEB (Streamlit)                         │
│  ┌──────────────────────────────┐  ┌─────────────────────────────────┐  │
│  │       Barre latérale         │  │          Zone de Chat           │  │
│  │ • Upload multiple de PDF     │  │ • Question (FR / AR / EN)       │  │
│  │ • Bouton Indexer             │  │ • Réponse + Sources citées      │  │
│  │ • Liste des cours indexés    │  │ • Panneau pédagogique :         │  │
│  │ • Bouton Vider la base       │  │   extraits & scores cosinus     │  │
│  └──────────────┬───────────────┘  └────────────────┬────────────────┘  │
└─────────────────┼───────────────────────────────────┼───────────────────┘
                  │                                   │
                  ▼ (Pipeline d'indexation)           ▼ (Pipeline de recherche)
┌─────────────────────────────────┐   ┌───────────────────────────────────┐
│ 1. extract_text(pdf) [PyMuPDF]  │   │ 4. search(question)               │
│    -> [{page, text, source}]    │   │    • Préfixe "query: "            │
└─────────────────┬───────────────┘   │    • Embed question               │
                  ▼                   │    • Top-K dans ChromaDB          │
┌─────────────────────────────────┐   └─────────────────┬─────────────────┘
│ 2. chunk(text)                  │                     │
│    -> Morceaux + chevauchement  │                     ▼
│       + métadonnées (source/p.) │   ┌───────────────────────────────────┐
└─────────────────┬───────────────┘   │ 5. ask_llm(question, contexte)    │
                  ▼                   │    • SDK google-genai             │
┌─────────────────────────────────┐   │    • Modèle centralisé (.env/cfg) │
│ 3. embed(chunks)                │   │    • Prompt strict anti-invention │
│    • Préfixe "passage: "        │   └─────────────────┬─────────────────┘
│    • multilingual-e5-small      │                     │
└─────────────────┬───────────────┘                     │
                  ▼                                     │
┌─────────────────────────────────┐                     │
│   STOCKAGE LOCAL (ChromaDB)     │◄────────────────────┘
│   Collection persistante +      │
│   vecteurs & métadonnées        │
└─────────────────────────────────┘
```

### Modèle de données et états

- **Document extrait** : Liste de dictionnaires par page contenant le nom du fichier (`source`), le numéro de page (`page`, indexé à partir de 1) et le texte nettoyé (`text`).
- **Morceau (*Chunk*)** : Unité stockée dans ChromaDB comprenant un identifiant unique (`nom_fichier_pX_cY`), le texte brut du passage, son vecteur d'embedding (384 dimensions) et ses métadonnées (`source`, `page`, `chunk_index`).
- **État de session Streamlit** : Historique des échanges (`messages` contenant question, réponse et liste des extraits sources associés) afin que l'affichage reste fluide sans relancer de requêtes à chaque interaction.

### Correspondance entre modules fonctionnels et interactions

- **Configuration centralisée** : Charge les variables d'environnement (`.env`), expose `GEMINI_MODEL` à un seul endroit, ainsi que les constantes de découpage (`CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`), le nom du modèle d'embedding et le dossier de persistance ChromaDB.
- **Brique PDF (`extract_text`)** : Reçoit un fichier PDF uploadé, lit chaque page avec PyMuPDF, ignore les pages vides et retourne le texte structuré page par page.
- **Brique Découpage (`chunk`)** : Découpe le texte de chaque page en segments avec chevauchement tout en conservant le lien vers le fichier et la page d'origine.
- **Brique Embeddings (`embed`)** : Charge `intfloat/multilingual-e5-small` une seule fois en mémoire et transforme une liste de textes en vecteurs numériques normalisés.
- **Brique Base Vectorielle (`search` + sauvegarde)** : Gère l'ajout des morceaux vectorisés dans ChromaDB, la liste des documents indexés, la réinitialisation de la collection et la recherche des `k` morceaux les plus proches d'une question.
- **Brique LLM (`ask_llm`)** : Unique point de contact avec `google-genai`. Construit un prompt système strict imposant de répondre uniquement à partir du contexte fourni, dans la langue de l'étudiant, en citant les sources, ou d'indiquer clairement que l'information n'est pas présente.
- **Documentation et environnement** : Dépendances épinglées, modèle de variables d'environnement sans secret, règles d'exclusion Git pour les fichiers sensibles et la base locale, ainsi qu'un guide pas-à-pas en français avec commandes Windows exactes.

### Étapes de réalisation après votre accord

1. Préparation de la configuration centrale, des dépendances Python et des fichiers d'environnement et de documentation.
2. Implémentation des modules métier séparés (`extract_text`, `chunk`, `embed`, `search`, `ask_llm`) abondamment commentés en français.
3. Assemblage de l'interface Streamlit avec gestion multi-PDF, chat multilingue et panneau pédagogique d'inspection des extraits.
4. Vérification syntaxique du code Python et livraison des explications simples de chaque fichier ainsi que des commandes exactes d'installation et de lancement sur Windows.
