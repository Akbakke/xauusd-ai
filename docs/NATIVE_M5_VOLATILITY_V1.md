# Volatilitet i fryst T1, forhåndsregistrering v1

Registrert 26.12.2026 før nye utfall ble koblet til prognosene. Integrator
eier kilde, fire enkeltplaner og endelig kontroll. Kildegrunnlag
`b7c411127`. Ingen trening, gradienter, kalibrering eller utvalg. T0,
T1 og alle indikatorer forblir uendret. Ingen DEV, TEST, GC, makro,
M1, handel, økonomisk konklusjon eller automatisk oppskalering.

## Spørsmål og avgrensning

Forstyrrer dagens volatilitets- og kompresjonsfelt første retning i
den fryste modellen? Den falsifiserbare hypotesen er at en uke gamle
verdier gir lavere betinget loggtap enn T1 med dagens verdier, også
utenfor funnutvalget. Test også samme bytte mot en enkel halvering av
avstanden fra 0,5. Demping endrer verken rang eller valgt side. Ved
manglende merverdi mot den kan bedre kalibrering være en forklaring.

Utgangspunktet er FXSCORE 001, terminal
`61bd10feed4e91de7dee8f2e0ae75554dd8e7443cccc8a58c1934609b5b9397b`.
Av 14 undersøkte inngrep ga eldre volatilitet ΔU −0,00046068074655
på 9 548 entydige av 24 576 utstedelser. Gjenbruk de lagrede
FXPROBE 002-prognosene akkurat der. Reproduser tellere, endringer,
årlige loggtap og samlet Brier. De øvrige 187 932 tidspunktene med
73 248 entydige er et eget utvalg. Tell direkte overlapp mellom de
fremtidige M5-stolpene i de to U-utvalgene. Samme år og overlappende
forløp gjør at dette fortsatt er gjenbrukte utviklingsdata.

## Låst sammenligning

Bruk HYBRID_DATA 001, CLOCK_GRAD 002, tre tidligere kvalifiserte
årsmodeller og HYT1 med uendret normalisering, 128 skjulte verdier
og de fem fryste avlesningene. Årsmodellen ser bare tidligere
TRAIN med 24 timers skille. Kvalifiseringskjeden verifiserer eldre
kvitteringer og arkiv. Hver ny plan binder filer, SHA-256, oppstart,
kilde, feltindekser, profil og versjonert oppskrift i NEXT_RUN_POLICY.
Uendret funksjon og ingen parameteroppdateringer. Ingen ny INITIAL,
gradient- eller WARM/COLD-trening for ren inferens.

| År | Tidligere TRAIN | Utstedt | Hel time | Entydig |
|---|---:|---:|---:|---:|
| 2022 | 70 590 | 70 881 | 67 740 | 27 928 |
| 2023 | 141 736 | 70 684 | 67 600 | 26 928 |
| 2024 | 212 420 | 70 943 | 67 847 | 27 940 |
| Samlet | | 212 508 | 203 187 | 82 796 |

Vurder alle kvalifiserte M5-slutter i opprinnelig rekkefølge. Hold
sluttkurs, utfall og avstand ±0,75 × siste lukkede H1 Wilder ATR14
ved prognosestart fast. Første M5 inngår, 12 sammenhengende M5.
Ni tusen tre hundre og tjueen ufullstendige timer får prognose.
Ingen endring i hvilken fasit som er tilgjengelig. Se [mål og
masker](NATIVE_M5_HYBRID_V1.md). Last kun inputfeltene fra
regnskapet i prognosetrinnet. Lagre rå og isolert q og seks masser
med UTC-nøkler, historiske indekser og siste treningstid. Behold
A, J, Ropp og Rned eksakt fra T1 og erstatt kun U i hovedtesten.
Vis separat hva som skjer med alle fem oppgavene ved fullt bytte.

| Plan i rekkefølge | Ett inngrep per variant mot samme T1 | Maksimalt antall modellkall |
|---|---|---:|
| VWHOLE | Hele feltgruppen med alder minst 1, 168 eller 336 timer | 3 968 |
| VPARTS | Kun ATR, kun kompresjon eller kun øvrig spenn med alder minst 168 timer | 3 328 |
| VPATH | Kun utgangen av lokal spesialist, kun de fem TF-utgangene eller alle seks, minst 168 timer | 4 160 |
| VSCORE | Frosne filer, T1 og U = 0,5 + (U_T1 − 0,5)/2 | 0 |

Siste tilgjengelige inputklare historiske rad på eller før grensen
i UTC. Gjentatte givere beholdes, også over helg. Bytt hele historien
i hver valgt kolonne før normalisering. Flytt også eksakte aliaser.
Se [feltruting](../gx1/audit/native_m5_volatility_routes_v1.py)
og fullstendig navne- og indeksliste i `protocol.raw.groups`.
Den tekniske profilen beholder alle åtte familier og D1-kontekst.

- ATR har 1 537 celler per tidspunkt med atr_z og atr_bps_14.
- Kompresjon har 3 629 celler med båndbredde, klemmetilstand,
  utløsningsalder, endring i båndbredde og BB-squeeze.
- Øvrig spenn har 3 204 celler med rvol_20, Parkinson, to
  representasjoner av relativt spenn og kurtose.

Unionen har 8 370 celler, inklusive 16 lokale koblinger mot fem
tidsrammer. Dette er gjentatte målinger og representasjoner av 13
TF-felt. Andre grener beholder blant annet ATR-skalerte avstander.
Selv et vellykket inngrep kan skyldes samspill med andre felt. Ved
bytte etter enkoding har givernes egne kontekstporter allerede virket.
De tre aktiveringsbyttene måler dermed relaterte, ulike mekanismer.
Tidligere felt kan danne uvante kombinasjoner med dagens marked.
Ingen av testene identifiserer effekten av å trene uten volatilitet.

## Statistikk og stopp

Sammenlign hver av de ni variantene og demping mot T1. Sammenlign
også ukebyttet mot demping. Lavere tap er bedre. Eneste forhåndsvalgte
kandidat er ukebyttet av hele gruppen for U. Alle øvrige inngrep er
diagnostiske. Vis år, måneder, samlet og utenfor opprinnelig prøve,
kalibrering, feilrettinger, opp og ned, vendinger og fortsettelser,
rekkefølge og seks utfall. Del Brier-endringen i middelavvik,
spredning og samvariasjon med fasit. Vis loggtap ved uendret og
byttet side. Del rå seksveis loggtap på de fem oppgavene og vis
rå aktivitet separat med parede intervaller.

Bruk uendrede ukeblokker på fire uker innen år med frø 20261221.
Samme trekk for alle, også uker uten bidrag, og egen nevner per
trekk. 100 000 trekk gir tosidig 95 % og ensidig 1 − 0,05/32
øvre grense. Familie 32 dekker de 14 opprinnelige rutene, 11 nye
sammenligninger og sju ekstra plasser. Kravene på begge utvalgene
er samtidige. For svekkelser i 57 eksisterende grupper brukes hele
aksen og 400 000 trekk, separat Holm innen hver av to kontroller
på 4 perioder × 57 grupper × 2 mål ved 0,05/32. Rapporter også
svakeste gruppe og utilstrekkelig støtte. Minst 100 fasiter og
100 valg av hver side over minst åtte UTC-uker for begge modeller.
Ingen slutning i grupper uten tilstrekkelig støtte.

Krev lavere U-loggtap med korrigert øvre grense under null og
lavere U-Brier mot begge kontroller samlet og utenfor prøven.
Krev lavere U-loggtap i 2024 og minst ett tidligere år, ingen
forverring i seksveis loggtap, seksveis Brier, aktivitets-Brier,
riktige opp og ned, fangede vendinger eller beholdte fortsettelser
samlet og i 2024 i begge utvalg. Ingen korrigert gruppeskade.
Bruk prosjektets støtteport for oppfølging. Brudd gir AVVIST
for videreføring, manglende støtte eller isolert usikkerhet gir
UAVKLART. Vurder styrken på selve retningsfunnet separat fra
kravene til en ny kandidat. Ingen valg av beste variant i ettertid.

Én tung prosess om gangen gjennom gx1_capped_run.sh med ny
kildekvalifisering, vertskontroll, engangsplan, arkiv og gjenlesing.
Uendrede grenser med 20 GiB, 512 MiB swap og 3 600 s modell,
3 630 s ytre grense per jobb. FXPROBE brukte 847 s for 1 440 pass,
4,73 GiB RSS og 1,09 GiB reservert GPU-minne. Lineært anslag
39, 33 og 41 minutter pluss eventuell ekstra kopiering. VSCORE
kjøres på CPU innen samme grense. Under 250 MiB ukomprimerte
nye prognosematriser. Ingen tett historikkmatrise for alle rader.
Stans ved ugyldig nøkkel, kilde, kontroll, tid, sannsynlighet,
vektendring, uventet antall kall eller vaktbrudd. Ingen ny start
av brukt plan. Uavhengig regnskap skal kontrollere alle 264
punktestimater og seks hovedintervaller før konklusjon.
