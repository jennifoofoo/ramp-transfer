# Plan: Prototyp "ramp-transfer"

## Context
Die Startup-These für Mike hängt an einer technischen Wette. Neue Werke für neue Materialien haben keine Historie. Etablierte Anbieter wie Giatec lernen pro Produkt über viele Werke, für neue Materialien gibt es diesen Datensatz aber nicht. Unser angenommener Edge ist **Transfer über verwandte Prozessschritte bzw. von der Pilot- zur Großanlage**: Ein Tabellen-Foundation-Model (TFM) bekommt Batches aus Nachbarprozessen in den Kontext und sagt dadurch schon mit wenigen Ziel-Batches brauchbar voraus.

Ob das funktioniert, ist unbewiesen. In der Recherche (Landkarte, Abschnitt 47) wurde kein Paper zu Transfer über Prozessschritte gefunden. Der Prototyp soll das in 1 bis 2 Tagen klären und eine ehrliche Grafik für Mike liefern, ob sie gut oder schlecht ausgeht.

## Frage, die der Prototyp beantwortet
Sagt ein TFM mit Nachbar-Batches im Kontext die Qualität eines neuen Prozesses bei 1 bis 20 Ziel-Batches besser vorher, und zwar mit stimmender Unsicherheit, als
- Modelle, die nur auf den Ziel-Batches trainiert sind, und
- naives Zusammenwerfen von Nachbar- und Zieldaten in einem klassischen Modell?

Und **wann schadet Transfer**, also wie ähnlich müssen die Prozesse sein?

## Setup
- Repo `~/Code/ramp-transfer` (existiert noch nicht), Python 3.12 mit `uv`, gleiches Muster wie `~/Code/search-vs-pretraining/pyproject.toml` (pytest in der dev-Gruppe).
- Abhängigkeiten: numpy, pandas, scikit-learn, lightgbm, `tabicl` (BSD-3, Haupt-TFM), matplotlib, pytest, ruff. TabPFN v2 optional als zweites TFM, nur intern.
- README und `.gitignore` (data/raw ignoriert, results/*.png bleibt drin).
- Check-Befehl: `uv run ruff check . && uv run pytest` (in der README als "check").

## Struktur
```
ramp-transfer/
  docs/specs/ramp-transfer.md   # diese Spec
  src/ramp_transfer/
    synth.py        # Generator verwandter Prozessfamilien
    real.py         # Loader NMC622-Datensätze
    models.py       # einheitliches fit/predict für alle Methoden
    conformal.py    # Jackknife+/CV+ Intervalle
    experiment.py   # Lernkurven-Runner (n, Wiederholungen, Methoden)
    plots.py        # Lernkurve + Coverage-Plot
  scripts/run_synth.py, scripts/run_real.py
  tests/
  results/          # PNGs + summary.md
```

## Daten
1. **Synthetische Prozessfamilie (Hauptexperiment).**
   - K Quell-Prozesse plus 1 Ziel-Prozess. Gemeinsame physikalische Features (z.B. Temperatur, Zeit, Feststoffanteil, Partikelgröße), dazu je Prozess 1 bis 2 eigene Features.
   - Zielgröße = gemeinsame nichtlineare Funktion + prozessspezifische Verschiebung und Skalierung + Rauschen.
   - **Ähnlichkeits-Regler `rho` ∈ {0.9, 0.6, 0.3, 0.0}** steuert, wie viel Struktur geteilt ist. So sehen wir, wann Transfer hilft und wann er schadet.
   - Quellen haben je 200 Batches.
2. **Echte Pilotdaten (Plausibilitätscheck).**
   - NMC622-Kalandrieren (18 Läufe, doi 10.17632/wwhm2frfmy.1) und Beschichten/Trocknen-DoE (12 Läufe, Data in Brief 2021).
   - **Download nur nach Rückfrage** mit Dateiname, Quelle und Größe. Ablage in eigenem Ordner `data/raw/`.
   - Gibt es gemeinsame Spalten (Rezeptur, Beladung, Porosität/Dichte), testen wir Transfer Beschichten → Kalandrieren. Sonst nur Few-Shot innerhalb eines Prozesses. Das wird im Ergebnis offen benannt.

## Methoden (gleiche Schnittstelle in `models.py`)
- A: Gradient Boosting nur Ziel (bei n < 5 Mittelwert-Baseline)
- B: Gauß-Prozess nur Ziel (sklearn)
- C: TabICL nur Ziel
- D: **TabICL mit Quell-Batches im Kontext** plus Spalte "Prozess-ID" (unser Ansatz)
- E: Gradient Boosting auf Quelle + Ziel gepoolt (fairer naiver Transfer-Vergleich)

## Protokoll
- Ziel-Batches n ∈ {1, 3, 5, 10, 20}, 30 Wiederholungen mit zufälligen Splits, fester Test-Satz von Ziel-Batches, die nie im Kontext landen.
- Metriken: RMSE normiert auf die Standardabweichung des Ziels; 80 %-Intervalle per Jackknife+ (ab n ≥ 5), Abdeckung und Breite.
- Laufzeit: CPU reicht, Größenordnung Minuten.

## Ergebnisse
- `results/learning_curve.png`: RMSE über n, eine Linie pro Methode, ein Panel pro `rho`
- `results/coverage.png`: Abdeckung und Breite
- `results/summary.md`: 5 Stichpunkte auf Deutsch, plus der Satz für Mike

## Akzeptanzkriterien und Entscheidungsregel
- Läuft durch mit `uv run python scripts/run_synth.py`, die Ergebnisse sind mit Seed reproduzierbar.
- **Transfer gilt als belegt (synthetisch)**, wenn D bei `rho` ≥ 0.6 und n ≤ 10 einen RMSE ≤ 0.8 × bestes von A/B/C erreicht, besser als E ist und die Abdeckung innerhalb ±5 Prozentpunkte von 80 % liegt.
- Bei `rho` = 0 wird ehrlich ausgewiesen, ob D schlechter ist als C (negativer Transfer).
- Das echte Experiment wird berichtet, wie es ausgeht, ohne Schwellwert.

## Tests (pytest)
- Generator: gleicher Seed ergibt gleiche Daten; `rho` = 0.9 ergibt höhere Korrelation zwischen Quell- und Zielfunktion als `rho` = 0.
- Conformal: Auf i.i.d.-Daten liegt die Abdeckung nahe 80 %.
- Kein Leck: Test-Batches tauchen nie in Kontext oder Training auf.
- Smoke-Test: Der Runner läuft mit Mini-Konfiguration (n = {3}, 2 Wiederholungen) für alle Methoden.

## Nicht im Umfang
- PDF-Agent für Batch Records und die Demo mit Chalk (Schritt 4) kommen erst, wenn das Ergebnis positiv ist.

## Verifikation
- `uv run ruff check . && uv run pytest` ist grün.
- `scripts/run_synth.py` erzeugt beide PNGs und die `summary.md`. Ich schaue mir die Plots an und prüfe sie auf Plausibilität: Die Baselines sollten mit wachsendem n besser werden.
- Am Ende ein Ergebnis in drei Sätzen: ob Transfer hilft, mit Grafik und Einschränkungen (synthetische Daten beweisen nur den Mechanismus).

## Erweiterung v2 (07.12.)
Anlass: Lauf v1 zeigte Transfer-Gewinn auch bei `rho` = 0. Ursache: Bei 4 fast linearen Einflussgrößen ähneln sich Zufallsfunktionen stark (Korrelation bis 0,9), die Negativkontrolle war also kaputt. Mit gemischten Quell-Messwerten verschwand der Gewinn, der Transfer selbst ist echt.

1. **Saubere Gegenproben:** 6 gemeinsame Einflussgrößen. Die Quellen bilden eine Familie (Anteil 0,9 an `f_shared`). Der eigene Anteil des Ziels wird auf einer Referenzstichprobe gegen `f_shared` und alle Quellfunktionen orthogonalisiert. `rho` ∈ {0.9, 0.6, 0.3, 0.0, -0.6}, negativ heißt irreführende Nachbarn.
2. **Stärkere Vergleichsmodelle:**
   - F: Korrekturmodell. Basismodell auf den Quellen, GP auf den Residuen des Ziels, die klassische Scale-up-Methode.
   - G: GP gepoolt mit ARD über Merkmale und Prozess-One-Hot, als Multi-Task-Näherung.
3. **Schutzschalter H:** Wählt per Kreuzvalidierung auf den Zielbatches zwischen C und D (ab n ≥ 3, sonst D).
4. **Beton (UCI 165):** Familien nach Bindemittel (nur Zement, +Schlacke, +Flugasche, beides). Jede Familie ist einmal Ziel, die anderen sind Quellen.

Erfolgskriterium zusätzlich: D bzw. H schlägt F und G bei n ≤ 10. Bei `rho` ≤ 0 ist H nicht schlechter als C (±5 %).

## Robustheitsprüfung v3 (08.12.)
Anlass: unabhängiger Code-Review (Funde: Mischungs-Leck im Beton kritisch; synthetische Familie nur ein Seed; decide() prüft H nicht und Coverage bei n<5 nie; G mit weniger GP-Restarts).
- Beton: Duplikate entfernt (1.005 Zeilen, 428 Mischungen), Test = alle Altersstufen von 30 % der Mischungen, 5 Testsätze je Familie, 10 Wiederholungen.
- n ∈ {0, 1, 3, 5, 10, 20}; n = 0 trennt "Vorwissen" von "schnellem Lernen".
- Zusätzliche Gegner: CatBoost (nur Ziel, gepoolt), TabPFN 3.5 mit Nachbarn im Kontext (lokal, Lizenz-Token bleibt auf dem Mac). G mit gleichen Restarts wie B.
- Auswertung: Verhältnis mittlerer RMSE D bzw. H zum besten starken Gegner, 95 %-KI per zweistufigem Bootstrap (Testsätze, dann Wiederholungen). Bester Gegner wird vorher fest gewählt, das bevorzugt den Gegner.
- Offen gelassen: Synthetik mit mehreren Funktions-Seeds und Shift-genauer Orthogonalisierung (Review-Punkte 2 und 6), nicht neu gerechnet.
