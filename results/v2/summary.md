# Ergebnis v2 (08.12.2026)

Fehler = RMSE / Standardabweichung des Ziels, Median über 20 Wiederholungen. Grafiken: `concrete_curve.png`, `synth_curve.png`, Tabellen: `decision_*.csv`.

## Echte Daten: Beton (UCI, 4 Bindemittel-Familien, jede einmal "neues Produkt")
- TabICL mit den anderen Familien im Kontext (D) senkt den Fehler bei 1 bis 5 Batches um 50 bis 70 % gegenüber dem besten Modell ohne Vorwissen (z.B. Flugasche bei 3 Batches: 0,36 statt 1,10).
- D schlägt in allen 4 Familien und bei jeder Batch-Zahl auch die starken Vergleiche: Korrekturmodell (F), Multi-Task-GP (G), gepooltes Gradient Boosting (E). Abstand zum besten davon etwa 10 bis 30 %.
- Unsicherheit (80 %-Intervalle, CV+): meist 71 bis 92 % Abdeckung, also brauchbar, aber nicht überall im Zielband.
- Einschränkung: Die Familien teilen dieselbe Physik und dieselben Merkmale. Das ist "neue Produktvariante", nicht "neuer Prozessschritt".

## Echte Daten: NMC622-Kalandrieren (v1, 9 + 9 Läufe)
- Niedrige Beladung als Vorwissen für hohe Beladung: 30 bis 50 % weniger Fehler bei 1 bis 3 Batches. Sehr wenige Daten, nur Hinweis.

## Synthetische Gegenproben (6 Einflussgrößen, fremder Anteil orthogonalisiert)
- Selbst bei hoher Ähnlichkeit (0,9) bringt Transfer nur 5 bis 10 % bei 1 bis 5 Batches, ab 10 Batches schadet er leicht.
- Bei unähnlichen oder irreführenden Nachbarn (0,3 / 0,0 / −0,6) schadet Transfer deutlich (Fehler 20 bis 70 % höher).
- Der Schutzschalter (H) fängt das erst ab etwa 10 Batches zuverlässig ab. Bei 1 bis 5 Batches bleibt das Risiko.
- Der Multi-Task-GP (G) ist synthetisch oft am besten. Das Korrekturmodell (F) ist synthetisch schwach.

## Urteil
- Transfer funktioniert stark, wenn die Nachbarn wirklich verwandt sind (Beton, Kalandrieren), und schlägt dann die klassische Ingenieursmethode.
- Er schadet, wenn sie es nicht sind, und das merkt man in den ersten Batches noch nicht. Ein Produkt braucht deshalb eine Ähnlichkeitsprüfung, die vor dem ersten Batch greift, z.B. über Prozess-Metadaten (Meta-Learning).
- Transfer über verschiedene Prozessschritte ist weiterhin unbewiesen. Belegt ist "neue Produktvariante mit verwandten Daten".

Satz für Mike: "On real concrete data, a tabular foundation model given related product families halves the prediction error for a new product's first batches and beats the classic engineering correction model. The open problem, and our wedge, is knowing which neighbors to trust before batch one."
