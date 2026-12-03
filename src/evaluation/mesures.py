"""Mesures communes aux benchmarks : temps, mémoire, et écriture de eval/benchmark_outils.csv.

Conditions identiques pour toutes les options d'un même composant : mêmes documents, mêmes questions, même
machine, même processus Python. La mémoire est le pic observé pendant le traitement :
- mémoire vive : pic de la mémoire résidente du processus au-dessus de son niveau de départ (échantillonnée) ;
- mémoire GPU : pic alloué par PyTorch (torch.cuda.max_memory_allocated), quand le GPU est utilisé.
"""
from __future__ import annotations

import csv
import platform
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from src import config

FICHIER_BENCHMARK = config.RACINE / "eval" / "benchmark_outils.csv"
COLONNES = ["composant", "option", "qualite", "temps", "memoire", "licence", "decision", "conditions"]


@dataclass
class Mesure:
    secondes: float = 0.0
    ram_pic_mo: float = 0.0
    gpu_pic_mo: float = 0.0
    details: dict = field(default_factory=dict)

    @property
    def memoire(self) -> str:
        texte = f"{self.ram_pic_mo / 1024:.2f} Go RAM" if self.ram_pic_mo >= 1024 else f"{self.ram_pic_mo:.0f} Mo RAM"
        if self.gpu_pic_mo:
            texte += f" + {self.gpu_pic_mo / 1024:.2f} Go GPU"
        return texte


class mesurer:
    """with mesurer() as m: ...  -> m.secondes, m.ram_pic_mo, m.gpu_pic_mo"""

    def __init__(self, gpu: bool = True, pas: float = 0.02):
        self.m, self.gpu, self.pas = Mesure(), gpu, pas
        self._proc = psutil.Process()
        self._stop = threading.Event()

    def _echantillonner(self):
        while not self._stop.is_set():
            self._pic = max(self._pic, self._proc.memory_info().rss)
            time.sleep(self.pas)

    def __enter__(self) -> Mesure:
        self._torch = None
        if self.gpu:
            try:
                import torch

                if torch.cuda.is_available():
                    self._torch = torch
                    self._gpus = range(torch.cuda.device_count())      # plusieurs GPU : pics additionnés
                    for d in self._gpus:
                        torch.cuda.synchronize(d)
                        torch.cuda.reset_peak_memory_stats(d)
                    self._gpu0 = sum(torch.cuda.memory_allocated(d) for d in self._gpus)
            except ImportError:
                pass
        self._depart = self._pic = self._proc.memory_info().rss
        self._fil = threading.Thread(target=self._echantillonner, daemon=True)
        self._fil.start()
        self._t0 = time.perf_counter()
        return self.m

    def __exit__(self, *exc):
        if self._torch is not None:
            for d in self._gpus:
                self._torch.cuda.synchronize(d)
        self.m.secondes = time.perf_counter() - self._t0
        self._stop.set()
        self._fil.join()
        self.m.ram_pic_mo = max(0.0, (max(self._pic, self._proc.memory_info().rss) - self._depart) / 2**20)
        if self._torch is not None:
            pic = sum(self._torch.cuda.max_memory_allocated(d) for d in self._gpus)
            self.m.gpu_pic_mo = max(0.0, (pic - self._gpu0) / 2**20)
            # Valeurs absolues : mémoire déjà occupée au départ (ex. poids d'un modèle chargé) et pic total observé.
            # Avec plusieurs GPU, somme des pics de chaque carte (légère surestimation s'ils ne sont pas simultanés).
            self.m.details["gpu_depart_mo"] = self._gpu0 / 2**20
            self.m.details["gpu_pic_absolu_mo"] = pic / 2**20
        return False


def machine() -> str:
    """Description courte de la machine, reprise dans la colonne « conditions »."""
    cpu = platform.processor() or platform.machine()
    try:                                   # Windows : nom commercial du processeur
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        pass
    ram = psutil.virtual_memory().total / 2**30
    gpu = "sans GPU"
    try:
        import torch

        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n:
            p = torch.cuda.get_device_properties(0)
            gpu = f"{n} x " * (n > 1) + f"{p.name} {p.total_memory / 2**30:.0f} Go"
    except ImportError:
        pass
    return f"{cpu}, {ram:.0f} Go RAM, {gpu}"


def ecrire_benchmark(composant: str, lignes: list[dict]) -> Path:
    """Remplace dans eval/benchmark_outils.csv les lignes de ce composant par les nouvelles."""
    FICHIER_BENCHMARK.parent.mkdir(parents=True, exist_ok=True)
    existantes = []
    if FICHIER_BENCHMARK.exists():
        with open(FICHIER_BENCHMARK, encoding="utf-8", newline="") as f:
            existantes = [r for r in csv.DictReader(f) if r["composant"] != composant]
    with open(FICHIER_BENCHMARK, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLONNES)
        w.writeheader()
        w.writerows(existantes + [{c: l.get(c, "") for c in COLONNES} for l in lignes])
    return FICHIER_BENCHMARK
