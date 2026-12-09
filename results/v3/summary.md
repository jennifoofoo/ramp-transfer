# Robustheitsprüfung v3, Beton (08.12.2026)

Aufteilung nach Mischung (keine Testmischung im Training), 5 Testsätze × 10 Wiederholungen je Familie, 95 %-KI per zweistufigem Bootstrap. Tabellen: `ci_*.csv`, Grafik: `concrete_v3_curve.png`.

- **Vorwissen wirkt robust:** TabICL mit Nachbarfamilien hat 35 bis 70 % weniger Fehler als das beste Modell ohne Vorwissen (alle KIs klar unter 1).
- **Das meiste davon gibt es schon ohne einen einzigen Batch:** Der Fehler bei 0 Batches liegt nahe dem bei 20.
- **Gegen starke klassische Modelle mit denselben Daten ist der Vorteil klein:** gegen CatBoost gepoolt 3 bis 19 % (signifikant v.a. bei Flugasche), gegen Korrekturmodell und Multi-Task-GP deutlicher.
- **TabPFN 3.5 (nicht kommerziell) ist meist 0 bis 15 % besser als TabICL.** Der Vorteil gehört der Klasse der Tabellen-Foundation-Models.
- **Schutzschalter:** kostet bei guten Nachbarn teils etwas (3 bis 5 Batches).

Urteil: Verwandte Daten sind der Hebel, das Modell ist nur ein kleiner Zusatzvorteil. Noch offen: ob der Nutzen mit mehr Nachbarn weiter wächst (Burggraben-Kurve) und ob es über Prozessschritte hinweg trägt.
