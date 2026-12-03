"""Génération (préparation de la semaine 3) : prompts versionnés, sorties structurées, modèles vision-langage.

Deux générateurs à interface commune, comparés par scripts/benchmark_vlm.py :
- GenerateurQwen  : Qwen2.5-VL-7B-Instruct à poids ouverts (outil du cahier des charges), via Transformers ;
- GenerateurClaude : API Claude d'Anthropic (option étudiée en remplacement).
"""
