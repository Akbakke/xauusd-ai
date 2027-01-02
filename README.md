# GX1 – parkert

Parkert 2. januar 2027. Her ligger bare det som trengs for å prøve **én modell** videre: den som sier **når gull svinger mye**.

- Den sier **ikke** hvilken vei gull går, og det er ikke vist at noe kan tjenes på den. Ingen modell i dette prosjektet er godkjent for handel.
- Den er låst og venter på én prøve på gullpriser fra 2027 og 2028. Planen er [docs/PHASE_1D_2027_V1.md](docs/PHASE_1D_2027_V1.md).
- Reglene står i [GX1_RULES.md](GX1_RULES.md).

## Hva du må gjøre, og når

| Når | Hva |
|---|---|
| Nå | Kopier mappen `C:\Users\Andre\GX1_2027_MODELLER` til en disk utenfor PC-en. Uten modellene kan ikke prøven kjøres |
| Desember 2027 | Be om at slippdatoene for 2028 føres inn. Det trengs ingen priser til det |
| 9. september 2028 eller senere | Skriv ja eller nei til å hente og lese prisene. Ingenting minner deg på det |

## Hva som er beholdt

| Hva | Hvor |
|---|---|
| De låste modellene | `GX1_RUNS/PHASE_1D_2027_V1_MODELS` |
| Generalprøven, med modeller og svar | `GX1_RUNS/PHASE_1D_2027_V1_DEV_20270102_004` og `…_004_ANSWER` |
| Kjøringene modellen kommer fra | `GX1_RUNS/PHASE_1D_V1_20270101_001` og `GX1_RUNS/PHASE_1D_V2_20270102_001` |
| Gullpriser på fem minutter, juni 2009 til juni 2026 | `GX1_DATA/data/native_xau/XAU_M5_NATIVE_2009_20260701_PAIR_WEEKCLOSED_20260927` |
| Nyhetskalenderen og VIX | `GX1_DATA/research/macro_calendar_20261228` og `GX1_DATA/research/cross_asset_fred_20260924/raw/VIXCLS.csv` |
| Kopi av alt dette, og den uavhengige kontrollen | `C:\Users\Andre\GX1_2027_MODELLER` |
| De eldre modellene som er trent, én mappe per kjøring | `GX1_RUNS/OLDER_MODELS`, med liste i `LIST.tsv` |

`GX1_RUNS` og `GX1_DATA` ligger i `/home/andre2`. De ligger ikke på GitHub.

## Koden

De 59 filene i `gx1/` som modellen bruker, er de samme som da den ble låst. Endre dem ikke. Lag nye filer ved siden av.

| Fil | Hva den gjør |
|---|---|
| `gx1/studies/phase_1d_2027_v1.py` | lærer, låser og prøver modellen |
| `gx1/studies/phase_1d_v2.py`, `phase_1d_v1.py` | læringen år for år på de gamle prisene, og kravene |
| `gx1/models/steady_expansion.py`, `frozen_expansion.py`, `clean_expansion.py` | trærne, formelen med fem tall og klokken |
| `gx1/audit/expansion_tcn_v1.py` | nettet |
| `gx1/labels/clean_expansion.py` | hva som regnes som en stor og ren time |
| `gx1/features/unrest_v1.py` og resten av `gx1/features/` | feltene modellen ser |
| `gx1/data/` | leser priser, kalender og VIX, og stopper lesing av låste priser |

Generalprøven viser at alt virker. Den tar rundt ett minutt, og svaret skal bli likt det som ligger i `…_004_ANSWER`:

```bash
scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.phase_1d_2027_v1 --rehearse 2024 --kept /home/andre2/GX1_RUNS/PHASE_1D_2027_V1_DEV_20270102_004 --score /home/andre2/GX1_RUNS/NY_MAPPE
```

Slik læres en ny utgave på de gamle prisene, til en ny mappe. De låste modellene røres aldri:

```bash
scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.studies.phase_1d_2027_v1 --rehearse 2024 --keep /home/andre2/GX1_RUNS/NY_MAPPE
scripts/gx1_capped_run.sh --class producer --mem 12G --cuda-producer -- .venv/bin/python -m gx1.audit.long_history_networks_v1 --kind frozen --device cuda --out-dir /home/andre2/GX1_RUNS/NY_MAPPE/NET_1 --years 2023-07-01 --seed 1
```

## Hva som er prøvd

Alt er målt på priser til og med juni 2026. De årene er brukt opp, så et nytt godt tall på dem er ikke et bevis.

| Spørsmål | Svar |
|---|---|
| Når svinger gull mye? | Det kan varsles litt bedre enn med klokke og kalender. Mest fordi uro varer. En formel med fem tall er nesten like god |
| Hvilken vei går gull? | Ikke vist. Prisen alene, statsnoten, sølv, renter, VIX, ordreboken, brudd, nivåer og nyheter er prøvd, med regler, trær og nett |
| Kan et utbrudd i en urolig time skilles fra et som snur? | Nei. Løftet over å følge alle utbrudd er bare store stolper |
| Tjener noe etter spread? | Nei |
| Sidestudie, valuta | USDJPY falt etter Tokyo-fiksen på gotobi-dager: 62,6 % av dagene fra 2022, og 63,8 % i 2005–2015. I snitt 2,6–4,5 pips før kostnad |

## Resten

- **Kode, tester og dokumenter** slik de var, ligger i git-merket `archive/before-parking-20270102` på GitHub. Én fil hentes tilbake med `git checkout archive/before-parking-20270102 -- STI`. Alle kjøringer og hva de viste, står der i `docs/RUN_LOG.md`.
- **Resultatmappene og de andre prisfilene er slettet** og kan ikke hentes tilbake. Prisene kan lastes ned på nytt fra OANDA.
- **EURUSD-prosjektet er slettet.** Koden lå ikke på GitHub.
