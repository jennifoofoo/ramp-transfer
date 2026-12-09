# Spec v4: Nachbarwahl vor Batch 1 und kluge erste Batches

## Ziel
v3 zeigt: Verwandte Daten sind der Hebel, das Modell nur ein kleiner Zusatz. Falsche Nachbarn schaden aber, und in den ersten Batches merkt man das nicht. v4 beantwortet zwei Fragen:

1. **Nachbarwahl:** Kann man nur aus Metadaten (Rezeptur, Rohstoff, Anlage), also vor dem ersten Ziel-Batch, vorhersagen, welche Nachbarprodukte helfen?
2. **Erste Batches:** Wenn das Modell selbst wählt, welche Rezeptur als nächstes gefahren wird, wie viele Probe-Batches spart das, bis die Vorhersage gut genug ist?

Satz für Mike, falls es klappt: "Wir wissen vor Batch 1, welche Daten helfen, und brauchen N Probe-Batches weniger bis zur Spec."

## Experiment 1: Nachbarwahl
- Pro Zielprodukt Nachbarn nach Ähnlichkeit ranken, nur aus Metadaten (z.B. mittlere Rezeptur je Gruppe, Rohstoff-Anteile, Gruppen-Merkmale). Keine Ziel-Labels.
- Varianten im Kontext von TabICL:
  - `none`: keine Nachbarn (heutiges C)
  - `all`: alle Nachbarn (heutiges D)
  - `topk_meta`: k ähnlichste nach Metadaten, k ∈ {1, 2, 3, 5}
  - `random_k`: k zufällige Nachbarn (Kontrolle)
  - `oracle_k`: die k Nachbarn, die im Nachhinein am meisten helfen (Obergrenze)
- Ähnlichkeitsmaße: Distanz der Gruppen-Mittelwerte (standardisiert), MMD auf den Features, später gelerntes Maß (Meta-Learning über die anderen Zielprodukte, leave-one-group-out).
- Kennzahl: Anteil der Lücke zwischen `random_k` und `oracle_k`, den `topk_meta` schließt. Dazu Fehler bei n ∈ {0, 1, 3, 5}.

## Experiment 2: Erste Batches wählen
- Pool möglicher Rezepturen des Zielprodukts. Start mit 0 Batches, Kontext = gewählte Nachbarn.
- Strategien für den nächsten Batch:
  - `random` (heutiger Stand)
  - `max_uncertainty`: breitestes Intervall (TabICL-Quantile)
  - `space_filling`: größter Abstand zu bisherigen Batches
- Kennzahl: **Batches bis zum Ziel-Fehler** (z.B. normierter RMSE ≤ 0,4) und Fehlerkurve über n = 0 bis 20.

## Daten
- Start auf Beton (UCI, schon da). Gruppen feiner schneiden als die 4 Bindemittel-Familien (z.B. Familie × Alter oder Familie × Fließmittel ja/nein), damit es genug Nachbarn gibt.
- Synthetik mit bekanntem `rho` als Kontrolle: Dort ist die wahre Ähnlichkeit bekannt, also prüfbar, ob `topk_meta` sie findet. Mehrere Funktions-Seeds (offener Review-Punkt aus v2).
- Weitere Datensätze mit vielen Gruppen: Kandidaten in `docs/datasets-next.md`. Download nur nach Okay.

## Protokoll
- Gleiche Splits wie v3: Testmischungen nie in Kontext oder Training, 5 Testsätze × 10 Wiederholungen, 95 %-KI per zweistufigem Bootstrap.
- Ein Job je (Datensatz, Zielgruppe, Variante), läuft auf Modal parallel, Ergebnisse im Volume.

## Akzeptanzkriterien
- `topk_meta` und `oracle_k` laufen auf Beton und Synthetik, mit Grafik "Fehler vs. k" je Variante.
- Active-Learning-Kurve mit allen drei Strategien und Tabelle "Batches bis Ziel-Fehler" mit KI.
- `results/v4/summary.md` mit ehrlichem Urteil, auch wenn nichts besser ist als `all` oder `random`.
- Check grün: `uv run ruff check . && uv run pytest`.

## Testfälle
- Ähnlichkeitsranking nutzt keine Ziel-Labels (Test: Labels permutieren ändert das Ranking nicht).
- Testbatches landen nie im Kontext, auch nicht über die Active-Learning-Schleife.
- Synthetik: Bei klar getrennten `rho` rankt `topk_meta` den ähnlichsten Nachbarn auf Platz 1.
- `oracle_k` ist auf den Testdaten nie schlechter als `random_k` (Plausibilität).
- Active Learning wählt jede Rezeptur höchstens einmal und nur aus dem Pool.

## Offen, nicht in v4
- Burggraben-Kurve (Fehler vs. Anzahl Nachbargruppen 1 bis 20) und Transfer über Prozessschritte. Beides braucht einen neuen Datensatz, siehe `docs/datasets-next.md`.
