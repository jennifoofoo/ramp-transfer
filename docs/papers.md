# Relevante Paper (Notizen zu v4)

Kurze Liste der Paper, aus denen einzelne Bausteine für v4 übernommen wurden oder die offene Punkte einordnen.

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

## Fertigung & Material-Transfer
- **Physics-Informed Feature Representations and Pretrained Tabular Foundation Models for Generalizable Melt Pool Geometry Prediction** — Enayet, Ahmed, Rahman (Nov 2026), https://arxiv.org/abs/2611.26235
  Transfer mit Tabular-FMs über Materialien und Prozessbedingungen in der Fertigung (LPBF); zeigt, dass reine Prozessparameter ohne passende Repräsentation über Materialien hinweg an Grenzen stoßen.
- **Out-of-the-Box Tabular Foundation Models for Bayesian Optimization in Materials Discovery** — Flöge, Bing, Grinsztajn, Kalfon (Nov 2026), https://arxiv.org/abs/2611.12491
  Nutzt Tabular-FMs direkt als Surrogat für sequentielle Versuchsplanung in der Materialentwicklung (nahe an unserem Experiment 3).
- **SteelBench v1.0** — Volkov et al. (2026), https://zenodo.org/records/18530558 (CC BY 4.0)
  Datensatz mit 17 Stahlfamilien für Grade-Shift-Evaluation (`src/ramp_transfer/steelbench.py`).
