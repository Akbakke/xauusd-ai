# CURRENT HANDOVER — H1 CPU-kontroll fullført

Kun `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
NEXT_RUN_POLICY.json eier status og admisjon. Root eier policy, launch og Git.
E=/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001.

## Status 13.12.2026

`M5_H1_DYNAMIC_LINEAR_20261213_001` er COMPLETE og forbrukt etter 743,2 s
fra claim til resultat. Én CPU-jobb med én numerisk tråd. Windows-boot 36
og all-WSL-tomgang er verifisert. Den første kontrollen etter omstart
fant fortsatt oppstartsprosesser. En ny observasjon besto på samme boot.
Plan 7252628d, RESULT c51fc16d, TERMINAL 01d4ec93. Verifiserte lokale
arkivkvitteringer i E har SOURCE 29 medlemmer (98a94852) og FINAL 8
medlemmer (a5e09f92). Eksakt terminalhash og artefaktstier står i policy.
Treningsportene er stengt, og juli 2026-TEST er forseglet.

Tre ekspanderende fold med fit fra 2021 og egne skåringsår 2023–2025.
Fit og skåring utelot de siste 60 minuttene ved hver relevant årsgrense
slik at H1-fasiten var moden før neste vindu. Matrisen har 354 550
kildeissues og 1 620 rå snapshotfelt fra alle fem native tidsrammer.
Skalering, to logistiske L2-hoder, prior og persistens ble estimert
kun i treningsdelen av hver fold. Persistens estimerte overganger fra kjent
H1-tilstand ved issue og falt tilbake på fit-prior ved ukjent tilstand.
Aktivitet ble skåret på kjent aktivitet, retning på kjent aktiv side,
og de tre klassene samlet på identisk kjent støtte for alle armer.

| Skåringsår | Fit-rader | Skåringsrader | OPP | NED | QUIET | Aktiv, side ukjent | Aktivitet ukjent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023 | 141736 | 70684 | 28662 | 28155 | 10115 | 668 | 3084 |
| 2024 | 212420 | 71208 | 31070 | 27267 | 9110 | 653 | 3108 |
| 2025 | 283628 | 70922 | 33968 | 26995 | 6387 | 465 | 3107 |


| År | Arm | Felles NLL | Felles Brier | OPP AP | NED AP | QUIET AP | Aktiv side-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023 | Logistisk | 1.7240 | 0.8777 | 0.4693 | 0.4666 | 0.3271 | 0.5188 |
| 2023 | Fryst fit-prior | 1.0141 | 0.6173 | 0.4282 | 0.4207 | 0.1511 | 0.5000 |
| 2023 | Persistens | 0.9874 | 0.6043 | 0.4614 | 0.4579 | 0.2539 | 0.5379 |
| 2024 | Logistisk | 1.0835 | 0.6666 | 0.4976 | 0.4167 | 0.3736 | 0.5019 |
| 2024 | Fryst fit-prior | 0.9946 | 0.6070 | 0.4607 | 0.4043 | 0.1351 | 0.5000 |
| 2024 | Persistens | 0.9642 | 0.5932 | 0.4968 | 0.4378 | 0.2419 | 0.5366 |
| 2025 | Logistisk | 1.1180 | 0.7006 | 0.5204 | 0.4208 | 0.2480 | 0.5072 |
| 2025 | Fryst fit-prior | 0.9471 | 0.5818 | 0.5044 | 0.4008 | 0.0948 | 0.5000 |
| 2025 | Persistens | 0.9285 | 0.5747 | 0.5280 | 0.4292 | 0.1423 | 0.5406 |


Den forhåndsbundne beslutningsregelen krevde begge konvergerte hoder og
gevinst på alle fem kriterier mot begge referanser i hvert år. Ingen
fold besto. Retningshodet nådde 500 iterasjoner i alle tre foldene.
Selv de deskriptive retningsskårene var under persistens i alle år.
Modellen tapte felles NLL og Brier mot begge referanser hvert år.
Mot persistens vant den NLL i 2/52, 10/53 og 7/53 uker. Modellen
valgte alle tre klasser i hvert år. OPP-andelen ved argmax var 26,7 %,
50,7 % og 27,7 % på kjent felles støtte. Begge aktive sider forekom
i stort antall i alle tre år.

Aktivitetshodet konvergerte. QUIET AP slo begge referanser i alle
tre år. Aktivitetens NLL alene tapte mot persistens i alle tre år,
og Brier slo persistens kun i 2024 (0,10793 mot 0,10877).
Rangeringen gir en avgrenset aktivitetshypotese. Det er fortsatt
uavklart hva en konvergert retningsmodell kunne oppnådd. Ingen
større modell, juni-skåring eller økonomisk replay er innrømmet
for denne kandidaten.

## Skjevheten i tidligere matchet juni-DEV

AUX0s 100 % OPP-valg besto da session/regime-vekten ble satt tilbake
til INITIAL (98,39 % til 20,05 %) og da eksplisitte biasledd ble
tilbakestilt. Gaten fjernet 0,001478 av gjennomsnittlig oppoverskift
på 0,144785 logit. Finalhodets projeksjon av den lærte representasjonen
bidro fortsatt med 0,142057 etter gateinngrepet. Kontrollen isolerer
et bidrag gjennom projeksjonen, uten å etablere at en enkelt konstant
offset forklarer alle rader.

På de fem frosne TRAIN-panelene var session/regime allerede på
91,40 % i oktober 2023. Den matchede kalenderflettingen reduserte
gjennomsnittlig W·h fra +0,15700 til +0,05681, mens juni fortsatt ga
100 % OPP og AUC falt fra 0,488036 til 0,429518. Fasit var 39,30 %
OPP. Rekkefølge påvirket nivået, og endringen ga ingen kvalifisert
retningsgevinst. Tidligere kontrollplaner står som forbrukt i
NEXT_RUN_POLICY.json. Se [matchet AUX0](docs/PRICE_FACT_AUX0_CONTROL_20261213.md)
og [læringsmetoden](docs/NATIVE_LEARNING.md).

## Gjenværende blokkering

Retningsgevinst utover persistens må demonstreres i kronologisk DEV
før den kan begrunne et større forsøk eller økonomisk kontroll.
Denne piloten brukte snapshots, et fast 60-minuttersmål og en
ikke-konvergert retningsløsning. Den avgjør derfor verken verdien
av de fulle native sekvensene eller den langsiktige GX1-oppgaven.
En egen aktivitetshypotese må måles på probabilistisk gevinst
utover persistens før den eventuelt inngår i en handlingsregel.

Bevar alle genuine åtte familier, fem tidsrammer og D1/makro-kontekst.
EXACT_ZERO, QUIET/FLAT og UNKNOWN er separate. Historisk kalender/as-of
og første publiserte makroversjon har fortsatt ukjent dekning.
M1 er utenfor scope. GC/MBP og eksterne makrovariabler utsettes.
Juni 2026 er gjenbrukt DEV. TEST fra 2026-07-01 er forseglet.
Ingen live/paper, broker/ordre, spending eller promotion.
Beregningshorisonten er ingen handelsregel.

## Oppryddingsgrense og drift

13.12 verifiserte vi ytterligere 2 153 slettede filer på 59 552 493
logiske byte og 27 tomme mapper. WSL 2 094 filer (inkludert 2 080
regenererbare cacher og ti ubrukte COLD003-utkast), Windows C to
duplikater og Mac 57 filer. Retention-eieren bekreftet DELETE_COMPLETE
for utkastene etter full prosessinnsyn. Første forsøk stanset før staging.
Kvittering i `/home/andre2/GX1_RUNS/GX1_CLEANUP_20261213_002/CLEANUP_SUMMARY.json`.

Opprydding verifisert:251,164116610GB logiske filer på3090,68,497764751GB
påMac og9,927538353GB WindowsC. Ikke lik målt fysisk friøkning.
Retention004 DELETE_COMPLETE d9978f6c/originaleb63903e,30619filer/1006mapper,
174547651438logiskeB; målt friøkning145239592960B. Tre/karantene er borte.
Ti linkedworktrees fjernet. Alle238 kandidater og180 komponenter uten aktive
innkommende referanser er borte (indeks9669cd37). Gjenværende15kallested/
93testkomponenter har levende eiere eller trenger konkret vurdering; ingen
flere slettinger er bevist trygge. DATA/RUNS ryddes bare via retentioneieren.
Bevar GX1_ENGINE/.git (CURRENTs fellesGit), SOURCE_DESIGNf4addbf1,
originalMacSOURCE7,79MB, seks andre aktiveSOURCE-par, sourcegapFINAL/produsent,
controller45da, aktive tmpkilderbc07/e64 og alle originalkvitteringer.

Én tung CURRENT-jobb gjennom capped runner med eksisterende vakter.
Kilde, policy og HEAD fryses under kjøring. Stabil langjobb sjekkes
etter omtrent 15–30 minutter eller sjeldnere. Oppstartsprosesser
må avslutte ordinært. SOURCE og FINAL verifiseres lokalt på 3090.
Pushautorisasjon gjelder kode, dokumentasjon, interne stier og
aggregerte bevis. Rådata, vekter og hemmeligheter forblir lokale.
