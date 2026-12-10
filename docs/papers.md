# Relevante Paper (Notizen zu v4/v5)

Kurze Liste der Paper, aus denen einzelne Bausteine übernommen wurden oder die offene Punkte einordnen.

## Tabular Foundation Models (Skalierung & Alternativen)
- **FirePFN: Fast In-Context Representation Encoding For Scaling Tabular PFNs** — Koch, Mladenovic, Lindauer, Tischler, Wever (Dez 2026), https://arxiv.org/abs/2612.05628, Code: https://github.com/LUH-AI/FirePFN (BSD-3-Clause)
  Offenes Tabular-FM mit linearem Hybrid-Backbone (Mamba-3 SSM + Gated Linear Attention + Gated DeltaNet) statt quadratischer Row-Attention. Skaliert auf Millionen Kontextzeilen und bringt einen `FirePFNRegressor` mit 999 Quantilen mit (trainiert auf demselben TabICLv2-`graph_scm`-Prior; braucht Linux + CUDA-GPU; Stand Dez 2026 liegt auf HF erst `fire-pfn.ckpt` für Klassifikation, `fire-pfn-regressor.ckpt` ist noch `# TODO`). Spannend als zweites offenes TFM neben TabICL und für große historische Bibliotheken.

## Kontext- und Nachbarauswahl vor Batch 1
- **CRUMB** — Heredge, Villani, Deshpande (Juni 2026), https://arxiv.org/abs/2606.11473
  Wählt für Prior-Fitted Networks kleine, verteilungsnahe Kontext-Subsets per MMD. Genau diese Idee steckt in `topk_mmd` (`src/ramp_transfer/neighbors.py`), hier auf Gruppenebene statt auf Einzelzeilen.
- **Robustness from the Prior: Regression in Context from Contaminated Tables** — Li (Dez 2026), https://arxiv.org/abs/2612.12150
  Zeigt, dass unpassende/kontaminierte Zeilen im Kontext einen bleibenden Fehler erzeugen, den auch mehr Daten nicht wegrechnen. Motiviert `topk_abstain`: lieber auf Transfer verzichten, wenn kein Nachbar nah genug liegt.

## Erste Batches & Unsicherheit
- **LUCoS: Latent Unsupervised Context Selection for Tabular Foundation Models** — Ipas, Gomez-Trenado, Romero-Zaliz (Mai 2026), https://arxiv.org/abs/2605.27254
  Cold-Start-Auswahl vor dem ersten Label als geometrisches Abdeckungsproblem. Dient als Einordnung für `space_filling` (DoE / Farthest-Point) in `src/ramp_transfer/active.py`.
- **EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference** — Braun, Jordan, Bach, Holzmüller (Dez 2026), https://arxiv.org/abs/2612.04473
  Trennt epistemische von aleatorischer Unsicherheit in Tabular-FMs. Erklärt, warum rohe Quantilbreiten (`max_uncertainty`) im kleinen Datenbereich verrauscht sein können und gegen `space_filling` geprüft werden müssen.
- **Predictive Inference with the Jackknife+ (CV+)** — Barber, Candès, Ramdas, Tibshirani (2021), https://arxiv.org/abs/1905.02928
  Verteilungsfreie Intervall-Kalibrierung über Out-of-Fold-Residuen; Grundlage für `cv_plus` in `src/ramp_transfer/conformal.py` (v5).

## Fertigung & Material-Transfer
- **Physics-Informed Feature Representations and Pretrained Tabular Foundation Models for Generalizable Melt Pool Geometry Prediction** — Enayet, Ahmed, Rahman (Nov 2026), https://arxiv.org/abs/2611.26235
  Transfer mit Tabular-FMs über Materialien und Prozessbedingungen in der Fertigung (LPBF); zeigt, dass reine Prozessparameter ohne passende Repräsentation über Materialien hinweg an Grenzen stoßen.
- **Out-of-the-Box Tabular Foundation Models for Bayesian Optimization in Materials Discovery** — Flöge, Bing, Grinsztajn, Kalfon (Nov 2026), https://arxiv.org/abs/2611.12491
  Nutzt Tabular-FMs direkt als Surrogat für sequentielle Versuchsplanung in der Materialentwicklung (nahe an unserem Experiment 3).
- **SteelBench v1.0** — Volkov et al. (2026), https://zenodo.org/records/18530558 (CC BY 4.0)
  Datensatz mit 17 Stahlfamilien für Grade-Shift-Evaluation (`src/ramp_transfer/steelbench.py`).
- **Big data collection in pharmaceutical manufacturing** — Žagar, Mihelič (*Scientific Data*, 2022), https://doi.org/10.6084/m9.figshare.c.5645578
  1.005 reale Produktions-Batches aus der Tablettierung (25 Produktcodes, 4 Stärken, API-Chargen-Gruppierung; `src/ramp_transfer/pharma.py`).
