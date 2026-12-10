# Öffentliche Datensätze für die nächsten Experimente

Stand: 2026-12-09. Recherche nur per Web, nichts heruntergeladen. Zeilen- und Spaltenzahlen stammen von den Landingpages, Spalten wurden meist NICHT einzeln geprüft ("ungeprüft" markiert). URLs wurden per Abruf oder Suchtreffer bestätigt.

Legende: A = Moat-Kurve (viele Gruppen, gleiche Spalten), B = Nachbarn aus Metadaten wählen, C = Prozessschritt-/Pilot-zu-Scale-up-Transfer.

## Ranking

### 1. SteelBench v1.0 (Zenodo) [A, B]
- URL: https://zenodo.org/records/18530558
- Lizenz: CC BY 4.0 und CC BY-SA 4.0 gelistet, LICENSE-Datei prüfen (kommerziell ok bei BY, bei SA Share-Alike-Pflicht)
- Größe: 1.636 Zeilen, 11 Inputs (C, Mn, Si, Cr, Ni, Mo, V, Cu, Al, austenitize_T, temper_T)
- Gruppen: 17 Stahlfamilien, 594 Grades; Herkunft MMPDS, NIMS, EMK, Kaggle, Labor
- Target: tensile_strength, yield_strength, elongation (kontinuierlich)
- Passt: A (17 Familien als "Produkte", gleiche Spalten), B (Grade und Familie plus Provenance-Spalten als Metadaten). Ausdrücklich für "Grade-Shift"-Evaluation gebaut, also genau unsere Frage.
- Caveats: Literatur/Labor, keine Werksdaten. 1.636 Zeilen auf 17 Familien heißt viele Gruppen unter 20 Zeilen. Auf der Seite nur `steelbench_core_open.csv` (197 kB) gelistet, die "full"-Variante fehlt. Fehlende Werte möglich.

### 2. Mechanical-properties database of steels (Mendeley) [A, B]
- URL: https://data.mendeley.com/datasets/jmwb9ddd43/1
- Lizenz: CC BY 4.0
- Größe: 3.234 Einträge, Spaltenliste nicht auf der Seite (ungeprüft)
- Gruppen: 12 Cluster von Processing-Bedingungen (Alloy Steel, Low Alloy, Ferritic/Martensitic, Carbon ...), Gruppen nach Stahltyp
- Target: Yield, UTS, Ductilität
- Passt: A mit 12 Gruppen und gut gefüllten Größen, B über Stahltyp/Processing-Label
- Caveats: Literaturkompilation, Gruppen vermutlich unbalanciert. Gruppenspalte muss erst nachgebaut oder bestätigt werden.

### 3. Pharma-Tabletten "Big data collection" (Žagar und Mihelič, Sci Data 2022) [A schwach, B, C]
- URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC8943063 (Daten auf figshare, DOI 10.6084/m9.figshare.c.5645578)
- Lizenz: Artikel CC BY 4.0, für den Datensatz selbst nicht separat genannt, auf figshare prüfen
- Größe: Laboratory.csv 1.005 Zeilen x 53 Spalten, Process.csv 27 Features pro Batch, plus Zeitreihen
- Gruppen: ein Medikament, 4 Produktcodes, 4 Stärken, 9 Batchgrößen (also nur ca. 4 Produkt-Gruppen mit je rund 250 Batches)
- Target: 6 Qualitätsgrößen (Dissolution avg/min, Restlösemittel, Impuritäten)
- Passt: C (Rohstoff-Labor, dann Tablettierung, dann Endprodukt-Qualität, Spalten teils geteilt). B (Produktcode, Stärke, Batchgröße als Metadaten). A nur mit 4 Gruppen, Gruppen aus Stärke x Batchgröße könnten mehr geben.
- Caveats: einzelnes Produkt, echte Werksdaten (gut für Realismus). Kaum Gruppen für Moat-Kurve bis 20.

### 4. SCM-blended concrete, globale Kompilation (Mendeley) [A, B]
- URL: https://data.mendeley.com/datasets/npwgdyy4np/2
- Lizenz: CC BY 4.0
- Größe: 1.456 Mixe, Spalten ungeprüft
- Gruppen: 136 Publikationen aus 27 Ländern
- Target: 28-Tage-Druckfestigkeit (plus Zug, Biege, E-Modul, Durability)
- Passt: A (Gruppe = Publikation, naheliegende Verlängerung des Concrete-Setups), B (Land, SCM-Typ, Mixparameter)
- Caveats: Quellenspalte steht nicht in der Beschreibung, evtl. nur Literaturliste. Nur 28 Tage. Viele Quellen mit wenigen Zeilen. Messprotokolle zwischen Papern uneinheitlich (das ist realistisch, aber verrauscht).

### 5. Multi-source Modified Concrete (Mendeley) [A, B]
- URL: https://data.mendeley.com/datasets/3ph7nk4jzz/1
- Lizenz: CC BY 4.0
- Größe: 2.578 Mixe, Excel mit mehreren Sheets
- Gruppen: 27 eigene Gruppen, 2 unveröffentlichte Sätze (18 und 48), Yeh 1998 (1.030, das ist unser UCI-Concrete, Achtung Doppelung), Yeh 2007 (103), 41 Paper
- Target: Druckfestigkeit, Slump, Biegefestigkeit, pH, Chloridmigration
- Passt: A, B. Identische Protokolle im Eigenanteil.
- Caveats: keine Gruppenspalte dokumentiert, muss aus Sheets abgeleitet werden. Enthält UCI-Concrete, Leakage in Evaluation beachten.

### 6. Multi-Stage Continuous-Flow Manufacturing Process (Kaggle, Liveline) [C]
- URL: https://www.kaggle.com/datasets/supergus/multistage-continuousflow-manufacturing-process
- Lizenz: auf der Seite nicht abrufbar, vor Nutzung prüfen
- Größe: aus Erinnerung rund 14.000 Zeilen x rund 110 Spalten (ungeprüft, Seite ließ sich nicht lesen)
- Gruppen: Maschinen in Serie und parallel, zwei Stufen, Assembly-Punkt
- Target: Messwerte des Outputs je Stufe (kontinuierlich)
- Passt: C. Stufe-1-Outputs sind Inputs von Stufe 2, anonymisierte Spaltennamen, aber klare Prozessreihenfolge.
- Caveats: Kaggle-Login zum Download, Zeitreihe in 1-Sekunden-Schritten (stark autokorreliert, Gruppen/Splits müssen zeitlich geschnitten werden), kaum Metadaten, Lizenz unklar. Stufen sind keine "Produkte".

### 7. Warwick NMC622 Beschichten und Trocknen (Data in Brief 2022) [C]
- URL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8703052/ (Artikel, DOI 10.1016/j.dib.2021.107720)
- Lizenz: CC BY 4.0
- Größe: DoE mit 12 Läufen, "Operating variables and responses.xlsx"
- Gruppen: keine, ein Pilotprozess
- Target: Elektrodeneigenschaften, Kapazitäten Halbzellen
- Passt: C zusammen mit unserem Kalandrier-Satz (wwhm2frfmy): gleiche Anlage (Megtec Pilot) und gleiche Chemie NMC622, Schritt 1 Coating/Trocknen, Schritt 2 Kalandrieren. Gemeinsame Spalten wie Beschichtungsgewicht/Porosität prüfen.
- Caveats: winzig (12 Läufe). Mendeley-DOI nicht gefunden, nur Artikel. Ob Läufe 1:1 auf die Kalandrier-Elektroden mappen, ist unklar.

### 8. Warwick Ultraschall Coating und Kalandrieren (Mendeley c62yn37d9h) [C]
- URL: https://data.mendeley.com/datasets/c62yn37d9h/4 (Artikel: https://pmc.ncbi.nlm.nih.gov/articles/PMC12819013)
- Lizenz: Artikel CC BY 4.0, Datensatz-Lizenz auf der Seite prüfen. DOI-Version in der Quelle widersprüchlich (/4 gegenüber .3).
- Größe: 48 Elektroden (30 Graphit-Anoden, 18 NMC622-Kathoden), je zwei JSON (vor/nach Kalandrieren), 3 Messpunkte
- Target: Dicke, Dichte; Prozess: Roll Gap, Web Speed, Coat Weight
- Passt: C (vorher/nachher je Elektrode, zwei Materialien als zwei "Produkte"). A/B nur mit 2 Gruppen.
- Caveats: Ultraschall-Spektren sind hochdimensional, tabellarisch nur die Metadaten nutzbar. Sehr klein.

### 9. LPBF High-Entropy-Alloy Process-Composition-Property (Mendeley) [A, B]
- URL: https://data.mendeley.com/datasets/xtwngr8dfx
- Lizenz: CC BY 4.0
- Größe: nicht angegeben (aus 38 Studien 2018-2024)
- Gruppen: Studien/Publikationen und Legierungsfamilien, laut Seite gibt es Splits "publication-grouped", "alloy-family", "composition-distance"
- Target: relative Dichte (primär), UTS, Yield, Härte, Dehnung
- Passt: A und B, Metadaten (Zusammensetzung, Prozess, Provenienz) sind drin, Evaluations-Splits schon vorbereitet
- Caveats: Datum der Seite 2026, jung und kaum erprobt. Zeilenzahl und Spalten ungeprüft. Viele fehlende Targets für Sekundärgrößen. Additive Fertigung, nicht Chargen-Produktion.

### 10. NIMS-Ermüdungsfestigkeit Stahl (Agrawal) [B, A schwach]
- URL: Katalog https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6853246/ ; NIMS MDR https://mdr.nims.go.jp ; verbreitete Kopie 312er Variante https://figshare.com/articles/Steel_Strength_Data/7250453 (anderer Satz, Yield/UTS)
- Lizenz: NIMS-Daten öffentlich, Nutzungsbedingungen von MDR prüfen. Figshare-Kopie nicht verifiziert.
- Größe: 437 Zeilen x 25 Spalten (Zusammensetzung, Normalisieren, Härten, Anlassen, Carburieren)
- Gruppen: Stahlklassen (113 Kohlenstoff, 258 niedriglegiert, 22 rostfrei), also 3 Gruppen
- Target: Ermüdungsfestigkeit (MPa)
- Passt: B (Prozessschritt-Flags als Metadaten), A nur mit 3 Gruppen. Kein direkter CSV-Download der Citrine-Version gefunden.
- Caveats: klein, schwer beschaffbar.

### 11. CiP-DMD (Zenodo) [C]
- URL: https://zenodo.org/records/8420132
- Lizenz: CC BY 4.0
- Größe: 847 pneumatische Zylinder, mehrstufige Zerspanung, Qualitätskontrollen verknüpft
- Passt: C (Stationen entlang einer Linie), ob Tabellen vorhanden sind, ist offen
- Caveats: in der Zenodo-Datei ist nur das Paper-PDF gelistet, Rohdaten und Spalten NICHT bestätigt. Zeitreihen-lastig. Erst Download-Link im Paper suchen.

### 12. Pharma-Tablettierung Riga (6 Formulierungen) und Ghent Ibuprofen [B schwach]
- URL: https://science.rsu.lv/en/datasets/direct-compression-of-lubricated-mixture-of-microcrystalline-cell/ ; https://data.mendeley.com/datasets/drwddcpyn7
- Lizenz: ungeprüft
- Größe: klein (6 Formulierungen, Kompaktor-Simulator)
- Gruppen: 6 Formulierungen mit bekanntem MCC/Calciumphosphat-Verhältnis, also Metadaten = Rezept
- Target: Härte, Zugfestigkeit
- Passt: B als Mini-Test "Rezeptähnlichkeit sagt Nachbarn vorher". Zu klein für A.

### 13. Alkali-activated Concrete (Zenodo) [A, B schwach]
- URL: https://zenodo.org/records/7805018
- Lizenz: CC BY 4.0
- Größe: 1.630 Mixe, ca. 2,6 MB
- Target: Druckfestigkeit (plus CO2-Fußabdruck)
- Caveats: alles aus einer Quelle (Xie 2020) kompiliert, keine Quellenspalte, andere Binderchemie als Zement. Als weitere "Produktfamilie" neben Concrete tauglich.

### 14. Injection-Molding Production Data (B2SHARE, SKZ/Fraunhofer IPA) [C/B schwach]
- URL: https://b2share.eudat.eu/records/v64sz-f0f41
- Lizenz: ungeprüft
- Größe: 303 Teile, 28 Versuchspunkte, 396 Features pro Zyklus
- Target: nur OK/NOK-Labels, keine kontinuierliche Qualität
- Caveats: Klassifikation, eine Maschine. Nur der Vollständigkeit halber.

## Schwach oder ungeeignet (kurz)
- Bosch Production Line Performance (Kaggle, ca. 1,18 Mio Zeilen): echte Linien/Stationen, aber binäres Pass/Fail, anonymisierte Features, Kaggle-Wettbewerbsregeln, Login. Nur Linien-Struktur nutzbar, kein stetiges Target. https://www.kaggle.com/c/bosch-production-line-performance
- SECOM (UCI 179): 1.567 x 591, Pass/Fail, keine Gruppen. https://archive.ics.uci.edu/dataset/179/secom
- Wine Quality (UCI 186, CC BY 4.0): 4.898 Zeilen, aber nur 2 Gruppen (rot/weiß), Target ordinal Sensorik. https://archive.ics.uci.edu/dataset/186/wine+quality
- NIST AM-Bench: Mess- und Simulationsvalidierung, keine tabellarische Parameter-zu-Property-Tabelle. https://www.nist.gov/ambench
- Warwick Slurry Ultraschall (Mendeley vhdf9shds2): 4 Feststoffgehalte, Wellenformen, kein Tabellen-Target. https://data.mendeley.com/datasets/vhdf9shds2/2
- Zusätzlich gefunden, nicht geprüft: Zenodo AlSi10Mg LPBF (178 Proben, https://zenodo.org/records/10008435 vermutlich) und Ti-6Al-4V LPBF (42 Parameterkombis, https://zenodo.org/records/6587905), je eine Legierung, nur als Prozess-Gruppen nutzbar. Mendeley "Data Model for Injection Molding and Blow Molding" (https://data.mendeley.com/datasets/gtnb4j7bfx, Peru, Produktionsaufträge mit Maschine/Schicht/Produkt) wäre ein A-Kandidat mit echter Gruppenstruktur, aber Target Gutteile/Ausschuss statt Qualitätsmaß, ungeprüft.

## Lücken
- Kein echter öffentlicher Satz gefunden, der mehrere Werke/Linien mit gleicher Spaltenstruktur UND stetiger Qualität UND Rezept-Metadaten kombiniert. Realistisch bleiben Literaturkompilationen (Stahl, Beton) als Ersatz fürs "viele Produkte"-Setting.
- Kein durchgängiger Batterie-Satz (Mischen, Coating, Kalandrieren, Zelle). Warwick-Sätze sind einzelne Schritte, kleine DoEs.

## Empfehlung
- A (Moat-Kurve): SteelBench (17 Familien, Grade-Shift vorgesehen), als Zweitsatz die Steel-Mechanical-Properties-DB (12 Gruppen, 3.234 Zeilen) oder SCM-Concrete (136 Publikationen) zur Absicherung.
- B (Nachbarn aus Metadaten): SteelBench (Grade, Familie, Provenance) bzw. LPBF-HEA (Zusammensetzung, Prozess, Studie), jeweils Ähnlichkeit nur aus Metadaten schätzen und gegen echte Fehlerreduktion testen.
- C (Schritt/Pilot zu Scale-up): Pharma-Tabletten Žagar (Rohstoff, Tablettierung, Endqualität, 1.005 Batches) als realistischster Satz, für Batterie die zwei Warwick-DoEs (Coating/Trocknen 12 Läufe plus Kalandrieren) als Mini-Test, wenn die Elektroden-IDs zusammenpassen.
