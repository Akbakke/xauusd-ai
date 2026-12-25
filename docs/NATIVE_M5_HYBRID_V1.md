# GX1 · forhåndsbinding HYBRID v1 · 25.12.2026

Kildegrunnlag 57d295cd095b48371f4d89fecdba69d70388d8d4. Én låst
kandidat er T1 + S + R med regimesoftmax, lik vekt i 2022. Samme
PROGNOSEFIL per gren brukes i alle blandinger. Dette er gjenbrukte
TRAIN-år. Ingen påstand om urørt bekreftelse, netto eller handel.
Separate engangskvitteringer binder SHA, kildecommit, innganger og vert.
Ingen variantutvelgelse, ekstra seed eller automatisk oppskalering.

## Kilde og spørsmål

Ved hver fullført native XAUUSD M5 fra tidligere T75-akse, utsted før
fasit. Hold av de neste tolv sammenhengende stolpene inkl. første.
Bruk gjeldende close ± 0,75 × siste lukkede H1 Wilder ATR14. Ufullstendig
time beholdes og merkes. Ingen utfylling eller retning ved uklar orden.
År 2022/23/24, tidligere 2021 til og med året før, bare issue + 24t
strengt før 1. januar UTC. Forvent 70 590 / 141 736 / 212 420 tidligere,
70 881 / 70 684 / 70 943 senere og 67 740 / 67 600 / 67 847 komplette.
Bruk bare testet akselikhet, behold alle forskjeller ved avvik. Én
prognose per år, modell og nøkkel (rows, issue). 2024 slutter 30.12.
23.55 UTC. TEST, M1, ekstern makro og GC er stengt.

T beholder hele teknisk profil med åtte familier og fire egne D1-felt.
471 lukkede D1 ved kaldstart. CLOCK_GRAD 002 eier evalueringsfilene.
F22R, F23R, F24R gjenopprettes med egen normalisering og årsmodell for
tidligere TRAIN. Krav om identiske kontrollprognoser. Bare den fryste
128-vektoren mates til T1. T0 beholder egne mål. Gammel +5 til +60
sammenlignes aldri med en fersk time. H1_T75_FIRST_SCORE er egen
sammenlignbar referanse for U. Ingen ny vekting av indikatorfamilier.

Prissøylene er felles for S0, S og R. Se eksakte innstillinger i
native_m5_hybrid_encoders_v1.recipe(). 96 observerte M5, tidligere slutt,
logforhold, faktisk tidsavstand, kontinuitet og spennmaske. Ingen senere
stolper i uttrekk. Kompakt [TS2Vec](https://arxiv.org/abs/2106.10466)
med 128 utganger, fem residualnivåer, overlapp 16/32/48 og ett pass,
frø 20261225. Ingen gjennomsnittsmodell. [MultiRocket](https://arxiv.org/abs/2102.00457)
og [HYDRA](https://arxiv.org/abs/2203.13652) bruker separate rå- og
differansebanker med 2 016 og 512 oppsummeringer. Hver får tidligere
TRAIN-skala og fast 64-dimensjonal projeksjon. R bruker 64 + 64.
Ingen brede matriser per år. Ingen MiniRocket, HMM eller kalibrator.

## Måling

01 tidligere Jeffreys-rate og harde regler for siste time og siste
observerte treff. 02 T0. 03 T1. 04 S0. 05 S. 06 MultiRocket. 07 HYDRA.
08 R. 09 T1+S. 10 T1+R. 11 S+R. 12 T1+S+R. 09–12 har lik vekt.
13 konstante frie vekter. 14 regimevekter. 01–12 og 13 vs 12 er
diagnostikk. Kontroller alle par, 12 mot enkeltmodeller, og 14 mot 12.

A på alle komplette, J på treff, U på entydige første, Rup/Rdown på
første opp/ned. Tilstandene i rekkefølge er ingen, kun opp, kun ned,
opp-ned, ned-opp og samtidig. Likningene i native_m5_hybrid_v1.law
er felles for mål, marginaler og skår. Kontroll med U erstattet av
tidligere grunnrate. Rapporter observerte støtteantall og loggtap per
maske. Ingen FLAT fra manglende treff. Gamle 288 horisonter, prisfakta,
lokal FLAT og prisbanediagnostikk beholdes separat. Ingen nye lærte
tidspunkts-, MAE-, topp-/bunn- eller 288-horisontprognoser fra hybriden.

Liten logistisk avlesning med felles TRAIN-z per gren, fast logodds fra
(p + 0,5)/(n + 1) der p er antall positive, nullstart, gjennomsnittlig
loggtap og 0,25 × kvadratnorm/2 (maksimal Bernoulli-krumning).
L-BFGS-B maks 50 steg, gtol 1e-7, ftol 1e-13, maksgradient under 1e-5.
Bruk bare grunnraten hvis n ≤ bredde eller færre enn 100 positive eller
negative eller færre enn 8 uker per utfall. Merk alle reserver. Ved
betinget nevner ≤ 1e-12 rapporter og bruk tilsvarende TRAIN-rate.
Kalibreringsintervaller i tideler. Streng retning, 0,5 teller som bom.

13 og 14 lærer samme betingede loggtap på entydige tidligere
fremoverskuende utstedelser, med 24t skille. 2022 kun lik fordeling.
2023 lærer av 2022, 2024 av 2022 og 2023. Softmax med tre konstantledd
og for 14 i tillegg fire z-skårer per gren. L2 0,01, samme løser og
nullstart. Log ATR-bp mot median av 120 foregående stengte H1,
effektivitet og fortegn av 12 timers close-endring, log RMS-forhold
6/24 lukkede H1. Manglende komponent merkes og skal stoppe uavklart
regimefit. Regimegrenser på effektivitet 0,25 og 0,5 gir sideveis,
overgang og trend med fortegn. Lav/normal/høy ved ATR-forhold 0,8 og
1,25. Vis opprinnelige faste grupper separat. Gren med vekt over 0,95
telles som dominerende. Hvert års parametere er låst før utstedelse.

## Avgjørelse og budsjett

To primære hypoteser i én Bonferroni-familie. 14 minus 03 på 2022–24
og 14 minus 13 på 2023–24. Begge krever ensidig øvre 97,5-persentil
under null for betinget loggtapsdifferanse, bedre U-Brier, punktbedring
i 2024 og et tidligere aktivt år, samt ingen tilbakegang for begge
retningers treffandeler, vendinger og fortsettelser samlet og i 2024.
14 må også slå 12 på begge U-tap i 2023–24. For seksklasseloggtap,
seksklasse-Brier og aktivitets-Brier er toleranse null på punktanslag
samlet og i 2024. Ingen oppskalering fra aktivitet alene.

Parvise fireukersblokker innen år ved utstedelse, eksisterende
stratified(), frø 20261221, 10 000 felles trekk for 95 % intervaller.
Krev minst 100 av hvert utfall og 8 uker per side og hvert kall der
det er relevant. Behold tynne grupper som uavklarte. Kontroller forverring
i U-loggtap og Brier i begge primærpar, samlet og per aktivt år i alle
forhåndsvalgte grupper. Holm 5 % i én familie, minst 100 000 trekk med
tilstrekkelig add-one-oppløsning, ikke-estimerbare p=1. Stopp ved
korrigert skade. Manglende primærstøtte eller usikker positiv effekt
gir UAVKLART. Feil vei eller brudd på øvrige punktkrav gir AVVIST.
Ingen egen DEV før alle krav for den låste kandidaten er oppfylt.

Én tung jobb om gangen. Bruk eksisterende capped kontroll, 12 GiB for
dataprodusent, 4 GiB for audit og godkjente beskyttede modellruter.
Fryst Transformer maks 1 678 kall, estimert 1 050 s fra 832 kall på
522 s. Syntetisk første måling 256/192 rader, 1 tråd, maks RSS
592 344 KiB. S0/S/MultiRocket/HYDRA henholdsvis 134/130/903/312 µs per
rad ved batchinferens. Anslått 40/428/537/157 s for største år, kontroll
av faktisk ressursbruk kreves. 20 GiB og 512 MiB swap er yttergrenser.
Krev egne kilde-, vert-, INITIAL-, gradient-, WARM/COLD- og
engangskontroller. Bevar forbrukte planer, stans ved brutt identitet.
