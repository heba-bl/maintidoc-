# MaintiDoc : livrable 1

**Équipe BAETOUTY-SAHIA** : Hibatallah BAETOUTY, Abdelali SAHIA
**Module** : IA générative multimodale, EMSI 2026

## Objectif du projet
MaintiDoc est un assistant documentaire multimodal et agentique pour les techniciens de maintenance d'une flotte fictive de véhicules.
Il couvre deux familles liées au véhicule : OBD (codes de défaut) et dashboard (voyants). À partir d'une question et d'une photo de voyant, il répond avec des sources vérifiables, consulte l'historique du
véhicule via MCP et prépare un ticket, créé seulement après approbation humaine. Il ne pose aucun diagnostic garanti et ne pilote rien.

## Contenu du ZIP
- `L1_MaintiDoc_BAETOUTY-SAHIA_Rapport.pdf` : rapport complet (parties 2.1 à 2.6).
- `L1_MaintiDoc_BAETOUTY-SAHIA_LienGitHub.txt` : URL du dépôt GitHub de l'équipe.
- `README.md` : ce fichier.
- `L1_MaintiDoc_BAETOUTY-SAHIA_Corpus/` : 48 documents, `inventaire.csv` et `prompts_corpus.md`.

## Structure du dépôt
```
maintidoc/
├── README.md
├── .gitignore
├── docs/diagrammes/      sources des diagrammes (Mermaid, SVG)
└── corpus/
    ├── inventaire.csv
    ├── prompts_corpus.md
    ├── documents/famille_1/   OBD
    ├── documents/famille_2/   dashboard
    └── images/
```
