# Matchet kontroll av hjelpegradientene

Hjelpevekt 0,0 ga ingen kvalifisert prisforbedring. Modellen valgte UP for
alle kjente prisutfall i både TRAIN og juni. Rangeringen, QUIET og den lokale
gatefordelingen ble samlet sett svakere.

## Hva som ble kjørt

SCI005 var én kronologisk passering med 354 550 TRAIN-rader og 3 694
optimizeroppdateringer. Seed 20260911, bitidentisk INITIAL, normalisering,
kausale vinduer, åtte spesialistfamilier, fem tidsrammer og alle 7 250
output ble bevart. Hjelpegradientene var frakoblet og den delte
prisgradienten var positiv etter første hodeoppdatering
(L2 0,003399616). WARM/COLD matchet bitidentisk i full10 og tilstanden
utenfor treningen.

Matchet juni 002 skåret begge frosne cursor-3694-modeller på de samme
6 024 radene, med 126 forwards, null optimizeroppdateringer og eksklusivt
kutt ved 2026-07-01 UTC. Juni er gjenbrukt utviklings-VAL. Juli-TEST forble
forseglet. Juni 001 stanset før første forward ved en ikke-persistent
fabrikkbuffer. Planen er lukket og feilarkivet bevart. Begge ekte
checkpointene besto full10-gjenoppretting på CPU før den separate 002-planen.

## Pris og rangering

| Populasjon | Måling | Original FINAL | AUX0 FINAL | Frossen TRAIN-prior |
|---|---|---:|---:|---:|
| TRAIN | UP-valg | 99,3438 % | 100,0000 % | 100,0000 % |
| TRAIN | Accuracy | 52,8206 % | 52,7982 % | 52,7982 % |
| TRAIN | Pris-NLL | 0,697515 | 0,696956 | 0,693725 |
| TRAIN | Pris-Brier | 0,502243 | 0,501706 | 0,498531 |
| TRAIN | RMS-normalisert MSE | 0,997453 | 0,997616 | 0,997614 |
| TRAIN | Innen-måned UP-logit-AUC | 0,527066 | 0,520256 | |
| Juni DEV | UP-valg | 98,9930 % | 100,0000 % | 100,0000 % |
| Juni DEV | Accuracy | 39,4367 % | 39,2986 % | 39,2986 % |
| Juni DEV | Pris-NLL | 0,735591 | 0,731890 | 0,708754 |
| Juni DEV | Pris-Brier | 0,541327 | 0,537773 | 0,514868 |
| Juni DEV | RMS-normalisert MSE | 3,428189 | 3,425665 | 3,420339 |
| Juni DEV | Innen-måned UP-logit-AUC | 0,501299 | 0,488036 | |

TRAIN har 87 482 665 kjente rad–horisont-par med 24 953 eksakt null
og 14 627 735 ukjente par. Juni har 1 471 494 kjente par med 102
eksakt null og 263 418 ukjente par. INITIAL-F32 har samme viste referansetall
som TRAIN-F64. Lavere UP-andel, pris-NLL under begge referanser og
bevart AUC feilet i begge populasjoner. Alle 288 horisonter har støtte
for rangering. AUC gikk ned på 242 av 288 TRAIN-horisonter og 184 av 288
juni-horisonter. I juni falt antallet horisonter med AUC over 0,5 fra
151 til 91. Rangeringen vekter hvert måned–horisont-par med antallet
sammenlignbare DOWN/UP-par. Detaljrapporten bevarer støtte og AUC per
horisont. De arkiverte prisskårene har forvekslingsmatrisene.

Skjevheten vises også før klassevalget. Summering av sannsynlighetene
fra kalibreringspanelet for juni gir gjennomsnittlig P(UP) på 56,70 %
for original, 56,38 % for AUX0 og 52,79 % for TRAIN-prioren. Faktisk
UP-andel var 39,30 % i samme kjente støtte. En annen beslutningsterskel
kan endre andelen UP-valg. Den parete AUC-en måler rangering før en
slik terskel og var 0,488036 for AUX0.

Den lokale session/regime-vekten steg fra 97,10 % til 98,67 % på de
samme fem TRAIN-panelene og fra 95,90 % til 98,39 % over juni. Den
målte vekten er en beskrivende observasjon i det lokale laget.
Arkivet inneholder vektene for alle åtte familier.

## QUIET, FSM-retning og første vending

NLL over alle 288 horisonter, fra original til AUX0. Hver kolonne
bruker sin opprinnelige kjente utfallsmaske.

| TF | TRAIN QUIET | TRAIN FSM-retning | TRAIN første vending | Juni QUIET | Juni FSM-retning | Juni første vending |
|---|---:|---:|---:|---:|---:|---:|
| M5 | 0,27556 → 0,29419 | 0,69445 → 0,69285 | 0,03546 → 0,04024 | 0,21896 → 0,23409 | 0,69976 → 0,69510 | 0,03997 → 0,04670 |
| M15 | 0,32985 → 0,38541 | 0,69477 → 0,69265 | 0,06651 → 0,08158 | 0,26542 → 0,30586 | 0,70288 → 0,69550 | 0,05866 → 0,06871 |
| H1 | 0,33827 → 0,38709 | 0,69151 → 0,69167 | 0,13552 → 0,16956 | 0,29262 → 0,31253 | 0,70499 → 0,69690 | 0,11031 → 0,11150 |
| H4 | 0,20794 → 0,22159 | 0,68631 → 0,68939 | 0,28672 → 0,32441 | 0,23175 → 0,23649 | 0,70914 → 0,70207 | 0,27749 → 0,28786 |
| D1 | 0,01912 → 0,02062 | 0,63341 → 0,69068 | 0,57956 → 0,60282 | 0,00178 → 0,00311 | 0,64238 → 0,70554 | 0,55416 → 0,53915 |

AUX0s seks rå retningsarrays på TRAIN er byteidentiske med autentisert
INITIAL, inkludert begge akser. Derfor kan den eksisterende binære
QUIET-skåren til INITIAL brukes eksakt på TRAIN. Juni-QUIET er beregnet
fra de allerede publiserte logitene og aktivitetsmaskene med den samme
binære skåreren. Ingen nye prognoser ble beregnet. QUIET NLL og Brier
ble dårligere på alle fem tidsrammer i begge populasjoner. AUX0 fant
ingen kjente QUIET-utfall under den harde avgjørelsen der klassen fantes.
Juni D1 manglet kjent QUIET-støtte, så recall er ukjent.

Vendingstallene viser hvorfor både fangst og falske varsler må med.
Ved native H1 og H4 i juni fanget AUX0 alle 347 og 121 unike kvalifiserte
hendelser, samtidig som den varslet på samtlige 2 441 og 1 393 kjente
negative vinduer. Ved native M5, M15 og D1 fanget den ingen. Full
per-horisont støtte, NLL, Brier, AUC, FLAT-recall og hendelsestall er
bevart for begge armer og alle tidsrammer.

## Ytelse og neste mekanisme

Prisskåreren gjenbruker nå maskerte F64-bidrag for horisonten og for
totalsummen. Tre parede syntetiske CPU-målinger ga median 10,92 → 7,63 s
(1,43×). Ved 4 105 rader og en kort sluttblokk var rapporten og tre
sidefiler byteidentiske med den gamle skåreren. TRAIN kan også dele
selve retningsskåringen med INITIAL ved full byteidentitet. Den
betingelsen holder for den arkiverte AUX0-kjøringen.

AUX0s uvektede hjelpetapsdiagnostikk beregnes nå uten autograd. Både
diagnostikk, pristap og prisgradienter matchet referansen eksakt.
I 31 parede syntetiske CPU-målinger ved B4 falt median tid for tap
og backward fra 40,62 til 39,80 ms. Hel GPU-treningstid er umålt.

Neste avgrensede mekanisme er den målte session/regime-dominansen og
det nesten konstante UP-skiftet i de lærte projeksjonene. Bind på
forhånd en frossen sammenligning på de samme fem TRAIN-panelene der
kun session/regime-vekten erstattes med autentisert INITIAL-verdi og
de øvrige lokale vektene renormaliseres proporsjonalt. Mål endring i
UP-logitens nivå og variasjon, pris-NLL og innen-måned AUC på all
støtte i panelene. En slik kontroll kan skille gatebidraget fra øvrige
endringer i den delte representasjonen. Ingen ny fit er innrømmet.
Senere stabilitet og økonomisk edge er ubevist.

## Verifiserte artefakter

Alle ligger under
`/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.

- `M5_PRICE_FACT_AUX0_SCI_20261212_005/RESULT.json` SHA-256 `ee1ca61783b78f89709bbc8555c6188a6d1206a9ffa89db3d6c598fa17fc9be3`.
- `M5_PRICE_FACT_AUX0_MATCHED_DEV_20261212_002/RESULT.json` SHA-256 `477d6baa1bfe5e31956aeb2aa00bba574b4c87a7eb942bbe0805390b1a8d2278`.
- `M5_PRICE_FACT_AUX0_MATCHED_DEV_20261212_002_FINAL_RECEIPT.json`
  SHA-256 `325cf54a7cf029b756778d562a3cc929e9181ad480196658f0100b1b9a3c71a5`.
  FINAL har 62 lokalt verifiserte medlemmer.
- `M5_PRICE_FACT_AUX0_CONTROL_REVIEW_20261213_001.json` SHA-256 `d57fe62507bf957986689e4f4f6d6b1b21a646b972c7532e7cf453b0acc74a1b`.
