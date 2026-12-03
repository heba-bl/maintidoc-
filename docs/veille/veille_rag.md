# Veille sur les bonnes pratiques RAG multimodal

**MaintiDoc, livrable 2 · Équipe BAETOUTY-SAHIA : Hibatallah BAETOUTY, Abdelali SAHIA · décembre 2026**

## 1. Méthode

**Questions de départ.** Comment découper des manuels riches en tableaux sans perdre le lien entre une valeur et sa
colonne ? Faut-il ajouter une recherche par mots-clés pour les codes OBD-II (P0420, V06, F14) ? Comment retrouver
une figure ou une photo avec une question en français ? Où appliquer les droits d'accès dans une base vectorielle ?
Comment mesurer, dès la semaine 2, que la recherche fonctionne ?

**Outils et période.** Du 27 novembre au 3 décembre 2026 : moteurs de recherche, arXiv, documentations officielles (PyMuPDF,
Docling, Qdrant, Microsoft Learn, Ragas), référentiel OWASP. Un assistant IA (Claude Code) a proposé des pistes. Chaque
lien a ensuite été rouvert par une seconde lecture indépendante qui a contrôlé le titre exact, les auteurs, la date et
les chiffres cités ; 41 sources ont passé ce contrôle, nous en retenons 22, lues par l'équipe (colonne `verifie_par`
de `sources_veille.csv`). Les sources datent de 2023 à 2026, sauf trois textes fondateurs : l'article RRF [S9] (la
méthode de fusion que nous appliquons), la distillation multilingue [S13] (la méthode de l'encodeur que nous avons
retenu) et BEIR [S20] (la référence des mesures de recherche).

## 2. Fiches thématiques

### 2.1 Découpage des documents

**Problème.** Chaque passage reçoit un seul vecteur : le découpage décide de ce qui pourra être retrouvé. Trop long, il
mélange plusieurs sujets ; trop court, il perd son contexte. Une ligne de tableau séparée de son en-tête ne veut plus
rien dire.

**Approches.** (1) Blocs de taille fixe avec chevauchement : simples ; 256 à 512 jetons offrent le meilleur compromis
entre fidélité et pertinence [S1], mais ces blocs coupent phrases, étapes et tableaux. (2) Découpage selon la structure (titres, tableaux, figures) : +5 points
d'exactitude des réponses (53,2 % contre 48,2 %) face aux meilleurs blocs fixes, de 512 jetons, sur des rapports
financiers [S2] ; c'est le principe du
HybridChunker de Docling [S4]. (3) Tableau conservé entier ou coupé entre deux lignes avec l'en-tête répété [S3][S4].
(4) En-tête de contexte rédigé par un LLM devant chaque passage : −35 % d'échecs de recherche dans les 20 premiers
résultats (de 5,7 % à 3,7 %), −49 % avec un BM25 contextuel en plus [S6].

**Avantages et limites.** La structure donne des unités de sens et des pages exactes, mais dépend de la détection
(titres, OCR). Les tailles optimales publiées viennent d'autres corpus [S1], et les résultats varient selon le corpus [S5] : à
vérifier sur le nôtre. Le contexte
rédigé par LLM coûte un appel par passage.

**Retenu pour MaintiDoc.** Découpage par structure (une section = un passage, 900 caractères visés), un élément par
tableau linéarisé « colonne : valeur » avec en-tête répété, une figure = un élément, et un en-tête de contexte
déterministe « titre du document — section » : nos quatre manuels ont des pages presque identiques, seul le titre les
distingue.

### 2.2 Recherche hybride et fusion

**Problème.** Les embeddings denses rapprochent les sens mais peuvent manquer un identifiant exact ; un code d'erreur
est mieux retrouvé par correspondance de mots [S6]. Or nos questions citent des codes (P0420), des voyants (V06) et des
repères (F14) qui ne diffèrent parfois que d'un caractère.

**Approches.** BM25 ou vecteurs creux à côté du dense ; BGE-M3 fournit les deux d'un seul modèle, et leur combinaison
améliore le nDCG@10 sur MIRACL (70,4 contre 69,2) [S7]. Fusion des listes : RRF, qui ne regarde que les rangs (k = 60,
valeur fixée lors d'une étude pilote) [S9], DBSF, ou combinaison pondérée des scores [S8][S10].

**Avantages et limites.** RRF ne demande ni réglage ni normalisation [S9] ; mais il ignore les écarts de score, et une
combinaison convexe réglée sur quelques requêtes annotées fait mieux [S10]. Attention : le k par défaut de Qdrant vaut 2,
pas 60 [S8] : il faut le fixer si l'on utilise la fusion de Qdrant. En français, le gain du lexical sur MIRACL est nul [S7] : à mesurer sur nos codes.

**Retenu pour MaintiDoc.** Listes dense et lexicale de BGE-M3, fusion RRF k = 60 calculée en Python (le rang de chaque
élément dans chaque liste reste visible pour analyser les échecs). La pondération réglée sur notre jeu de questions est
reportée en semaine 5, avec le reranker.

### 2.3 Recherche multimodale

**Problème.** Une question en français doit retrouver une figure, un schéma ou une photo de voyant, et une photo de
technicien doit retrouver la documentation qui lui correspond.

**Approches.** (1) Encodeur texte-image de type CLIP, rendu multilingue par distillation [S13] ou entraîné en
multilingue comme SigLIP 2 [S12]. (2) Description des images par un modèle vision-langage, puis indexation du texte :
sur des manuels industriels, résumer les images en texte donne une exactitude des réponses de 0,43, contre 0,37
avec des embeddings CLIP [S14]. (3) Recherche directe sur l'image de la page
(ColPali) : 81,3 de nDCG@5 contre 67,0 pour une chaîne texte, mais 257 Ko par page et un entraînement en anglais [S11].

**Avantages et limites.** CLIP est léger et local, mais faible sur les petits détails (lequel des voyants est allumé).
Les descriptions par VLM coûtent un appel par image. ColPali demande un VLM et beaucoup de mémoire.

**Retenu pour MaintiDoc.** Un encodeur CLIP multilingue, choisi par benchmark (9 questions sur 20 avec la bonne image dans
le top 5, contre 7 pour CLIP anglais) ; les figures restent aussi trouvables par leur légende dans l'index texte. Les
descriptions par VLM sont reportées en semaine 3 ; ColPali est écarté (mémoire, GPU de 12 Go).

### 2.4 Métadonnées et contrôle d'accès

**Problème.** Quand plusieurs groupes partagent une base vectorielle, un document d'un groupe peut ressortir dans les
réponses d'un autre : c'est le risque LLM08 de l'OWASP [S17].

**Approches.** Filtrer dans la requête vectorielle sur un champ de groupes (« Match Any », équivalent de IN) [S15][S18],
ou filtrer après coup les résultats (post-filtrage), ou cloisonner une collection par groupe.

**Avantages et limites.** Le pré-filtrage n'expose jamais un document interdit et garde un top-k complet ; il exige
un index de charge utile, à créer avant l'ingestion [S16]. Le post-filtrage peut vider le top-k et laisse un document
interdit influencer le classement. Le filtre n'est sûr que si l'application authentifie l'utilisateur et lit ses groupes
côté serveur [S18].

**Retenu pour MaintiDoc.** Filtre Qdrant sur `groupes_acces` dans chaque requête, index créé avant l'insertion, groupes
lus côté serveur, contrôle à l'ouverture des pages et des images, et journal des accès sans contenu brut [S17].

### 2.5 Évaluation de la recherche

**Problème.** Sans mesure, impossible de savoir si un réglage aide ou nuit, ni de comparer deux configurations.

**Approches.** Mesures de recherche (Recall@k, MRR, nDCG) sur un jeu annoté [S20][S21] ; mesures de réponse sans
référence calculées par un LLM (fidélité, pertinence) [S19] ; qualité des citations par vérification d'implication [S22].

**Avantages et limites.** Recall@k et MRR sont simples et reproductibles ; le nDCG gère une pertinence graduée [S20].
Les juges LLM n'ont pas d'échelle universelle et coûtent cher [S21] ; un jeu annoté reste partiel : des résultats non
jugés peuvent être bons [S20].

**Retenu pour MaintiDoc.** 20 questions rédigées par l'équipe avec élément attendu (document et page), dont 6 avec
photo, 4 ambiguës ou contradictoires et 3 d'accès ; Recall@5 et MRR@10 calculés par script pour deux configurations.
nDCG@5, fidélité et citations sont reportés en semaine 5.

## 3. Tableau de synthèse

| Bonne pratique | Sources | Décision | Justification pour MaintiDoc (code) |
|---|---|---|---|
| Découper selon la structure plutôt qu'en blocs fixes | [S1] [S2] [S4] | Appliquée | Manuels en sections et tableaux numérotés ; page citée exacte (`src/ingestion/decoupage.py`) |
| Un tableau = un élément, en-tête répété, lignes « colonne : valeur » | [S3] [S4] | Appliquée | Codes, voyants, couples : une valeur garde sa colonne (`src/ingestion/tableaux.py`) |
| En-tête de contexte devant chaque passage | [S6] [S4] | Appliquée (version sans LLM) | Titre et section suffisent à séparer les 4 manuels ; contexte rédigé par LLM écarté (un appel par passage) |
| Recherche hybride dense + lexicale | [S7] [S6] | Appliquée | Codes OBD et repères exacts (`src/recherche/moteur.py`, listes `texte_dense` et `texte_lexical`) |
| Fusion des listes par RRF, k = 60 | [S9] [S8] [S10] | Appliquée ; pondération reportée (semaine 5) | Sans réglage, rangs gardés pour l'analyse (`src/recherche/fusion.py`) |
| Encodeur texte-image multilingue | [S13] [S12] | Appliquée | Questions en français ; choisi par benchmark (`src/indexation/encodeur_image.py`) |
| Description des images par un VLM | [S14] | Reportée (semaine 3) | Le VLM arrive en semaine 3 ; il distinguera le voyant allumé, ce que CLIP ne fait pas |
| Recherche sur l'image de la page (ColPali) | [S11] | Écartée | 257 Ko par page, modèle VLM requis, GPU de 12 Go |
| Filtrage d'accès dans la requête, index avant ingestion | [S15] [S16] [S17] [S18] | Appliquée | Aucun document interdit ne peut ressortir (`src/acces/controle.py`, `src/indexation/qdrant_index.py`) |
| Contrôle à l'ouverture et journal des accès | [S17] [S18] | Appliquée | 403 sur page ou image interdite, journal sans contenu (`src/api/main.py`) |
| Évaluer la recherche par Recall@5 et MRR@10 | [S21] [S20] | Appliquée | `scripts/evaluer_recherche.py`, deux configurations |
| Évaluer fidélité et citations des réponses | [S19] [S22] | Reportée (semaines 3 et 5) | Pas encore de réponse générée en semaine 2 |

## 4. Sources

- [S1] X. Wang et al., *Searching for Best Practices in Retrieval-Augmented Generation*, arXiv 2407.01219, juillet 2024.
- [S2] A. Jimeno Yepes et al., *Financial Report Chunking for Effective Retrieval Augmented Generation*, arXiv 2402.05131, février 2024.
- [S3] Artifex, *Page — PyMuPDF documentation* (Page.find_tables), documentation officielle, novembre 2026.
- [S4] Docling Project, *Chunking — Docling*, documentation officielle, mars 2026.
- [S5] B. Smith, A. Troynikov (Chroma), *Evaluating Chunking Strategies for Retrieval*, rapport technique, juillet 2024.
- [S6] Anthropic, *Introducing Contextual Retrieval*, billet technique, septembre 2024.
- [S7] J. Chen et al., *M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation*, arXiv 2402.03216, février 2024.
- [S8] Qdrant, *Hybrid and Multi-Stage Queries*, documentation officielle, novembre 2026.
- [S9] G. V. Cormack, C. L. A. Clarke, S. Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR 2009 (texte fondateur).
- [S10] S. Bruch, S. Gai, A. Ingber, *An Analysis of Fusion Functions for Hybrid Retrieval*, arXiv 2210.11934, version de mai 2023.
- [S11] M. Faysse et al., *ColPali: Efficient Document Retrieval with Vision Language Models*, arXiv 2407.01449, juin 2024 (ICLR 2025).
- [S12] M. Tschannen et al., *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features*, arXiv 2502.14786, février 2025.
- [S13] N. Reimers, I. Gurevych, *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation*, arXiv 2004.09813, EMNLP 2020 (texte fondateur).
- [S14] M. Riedler, S. Langer, *Beyond Text: Optimizing RAG with Multimodal Inputs for Industrial Applications*, arXiv 2410.21943, octobre 2024.
- [S15] Qdrant, *Filtering*, documentation officielle, novembre 2026.
- [S16] Qdrant, *Indexing*, documentation officielle, novembre 2026.
- [S17] OWASP GenAI Security Project, *LLM08:2025 Vector and Embedding Weaknesses*, Top 10 for LLM Applications 2025, novembre 2024.
- [S18] Microsoft, *Security filters for trimming results in Foundry IQ (Azure AI Search)*, Microsoft Learn, novembre 2026.
- [S19] S. Es et al., *Ragas: Automated Evaluation of Retrieval Augmented Generation*, arXiv 2309.15217, septembre 2023.
- [S20] N. Thakur et al., *BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, arXiv 2104.08663, 2021 (texte fondateur).
- [S21] H. Yu et al., *Evaluation of Retrieval-Augmented Generation: A Survey*, arXiv 2405.07437, mai 2024.
- [S22] T. Gao et al., *Enabling Large Language Models to Generate Text with Citations* (ALCE), arXiv 2305.14627, mai 2023.

Adresses, types, dates exactes et thèmes : `docs/veille/sources_veille.csv`.
