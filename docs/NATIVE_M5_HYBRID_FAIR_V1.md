# GX1 XAUUSD – fem kontrollerte spor etter hybrid v1

Plan låst 25.12.2026 før nye prognoser. Utgangspunkt `a6c351f4c` og
MXSCORE 001 med SHA-256 `28fd6f4c4528e8b521f9f3efc34eae233bfcb82108663ae3be96cce41c17d542`.
[V1](NATIVE_M5_HYBRID_V1.md) og [ti tidligere par](NATIVE_M5_HYBRID_MATCHED_V1.md)
er lukket. De samme TRAIN-årene gjenbrukes til utvikling. Vi prøver å
finne bedre informasjon om første side, rekkefølge og vendinger når vi
endrer representasjon. Aktivitet måles separat. Ingen valg av vinner,
opptrapping, DEV, TEST, M1, GC, eksterne serier eller handelskjøring.

## Kilde og stopp før trening

FXAUDIT beregner kontrollfelt fra native M5 OHLC 2009–24 i ikke-tomme,
avsluttede UTC-intervaller på M5, M15, H1, H4 og D1. Undersøk alle ulike
stolper brukt i inputvinduene i 2021–24. Kontroller swing, runde nivå,
EMA20/50/100/200 med derivater og kryss, ATR/RSI14, momentum, sesjon,
posisjon i 20-stolpers spenn, lysgeometri, tilgjengelighet og fire egne
D1-felt. Minst 471 avsluttede D1 ved kaldstart. Krev eksakt FP32 for
lagrede vitner. Følg tre rader per år fra råpris gjennom normalisering
og masker, 14 innganger med aliaser og 48 encoderinngrep til T1. Kontroller
derivert U og reproduser alle 212 508 T1-prognoser fra CLOCK_GRAD 002.
Krev eksakt FP32-tilstand ved ordinær batch 256 og avvik høyst 1e−12 i
FP64-avlesning. Stopp ved brudd eller uavklarte forbindelser. Arkiver også
avvik. Vitnene dekker alle åtte familier. Ikke alle 1 617 oppføringer
får uavhengig formelkontroll. Antall oppføringer sier lite om ny informasjon.

FXPROBE måler T1 én rute av gangen på 8 192 jevnt fordelte utstedelser per
år fra hele 256-batcher, uten utfallsfilter. Bytt til sist tilgjengelige
giver minst sju dager tidligere. Krev reproduksjon før bytte. 1 440
framoverpass, ingen gradient eller refit. Mål endret U, gjennomsnittlig
absolutt endring, loggtap og Brier på kjent side, år og paret 95 % intervall.
Dette er diagnostikk uten korreksjon. Et bytte kan bryte sammenheng mellom
felt. Det beviser hverken kausal nytte eller hva modellen ville lært etter ny trening.

## Like rader og kontroll

Behold T0 med opprinnelige oppgaver, fryste T1-tilstander fra F22R/F23R/F24R,
indikatorer, tidsvekter, spesialister, masker og øvrige oppgaver. Ingen ny
trening av Transformeren eller nye tidshoder. M5 ved t, terskler ±0,75
siste lukkede H1 Wilder ATR14, de neste 12 sammenhengende M5. Samme
HYBRID_M5.npz, UTC-nøkler, klokker, maskerte A/J/U/Ropp/Rned og seksutfallslov
som i v1. Utsted også ved senere ufullstendig time. Frys samtlige lærte
parametere og transformasjoner før hvert prognoseår. Siste treningsrad må
være moden med 24 timer før første årsprognose. Selvveiledning bruker alle
modne prefiksrader fra 2021 uten framtidsfilter.

| Prognoseår | Tidligere TRAIN | Utstedt | Hele timer |
|---|---:|---:|---:|
| 2022 | 70 590 | 70 881 | 67 740 |
| 2023 | 141 736 | 70 684 | 67 600 |
| 2024 | 212 420 | 70 943 | 67 847 |

Krev 212 508, 203 187, 83 123, 82 796, 41 227 og 41 569 for utstedt, A, J,
U, Ropp og Rned. Én prognose per nøkkel. Samme standardisering på hele
tidligere prefiks, Jeffreys-grunnrate og logistisk middel med L2 0,25 fra
null, minst 100 per klasse i åtte uker og flere rader enn kolonner. J i
2022 bruker reserve. Kontroller initialgradient før hvert hode og gradient
under 1e−5 i opprinnelige koordinater etter høyst 50 L-BFGS-B-steg. Endre
numeriske koordinater med Cholesky av Hessian ved start for hele den nye
familien, behold tapsfunksjon og regularisering i opprinnelige koordinater.
Ingen frø-, terskel- eller periodsøk.

## Forhåndsvalgte par

| Forsøk | Kontroll | Forskjell |
|---|---|---|
| fxorig | fxcompact | Original mot kompakt arkitektur ved samme utsnitt |
| fxorig | fxpool | Siste punkt mot maksimum i samme trente nett |
| fxorig | fxzero | Selvveiledning mot identisk utrent start |
| fxlong | fxorig | 192 mot 96 M5 |
| fxmtf | fxorig | Legg til fire avsluttede tidsrammer |
| fxmr | hymr | MultiRocket uten projeksjon |
| fxhd | hyhydra | HYDRA uten projeksjon |
| fxr | hyr | Begge banker uten projeksjon |
| fxr | fxmr | Legg til HYDRA |
| fxr | fxhd | Legg til MultiRocket |
| fxsplus | fxraw | Samme T og prisgrunnlag, TS2Vec i stedet for flate priskanaler |
| fxmrplus | fxraw | Som over med MultiRocket |
| fxhdplus | fxraw | Som over med HYDRA |
| fxrplus | fxraw | Som over med begge banker |
| fxsplus | fxzplus | Selvveiledning ved samme T og start |
| fxmarket | fxorig | Legg til rekonstruksjon av siste maskerte M5 |

Test hver kandidat også mot T1. Andre par er diagnostikk.
Alle prisgrener bruker avkastning, åpning mot forrige slutt, kropp, spenn,
øvre og nedre skygge, sluttplassering, tidsavstand, kontinuitet og gyldig
spenn. Ny historikk må reprodusere v1 på hele felles aksen. MTF sender ti
tilsvarende kanaler og log1p av alder i perioder fra siste lukkede M15, H1,
H4 og D1 ved hvert M5-punkt, totalt 54 kanaler. Felles informasjon betyr
samme fryste 128 T-verdier pluss én representasjon av samme 96 × 10 priser.
FXRAW bruker 960 flate felt. Vi dupliserer ingen indikatorpakke.

### Original TS2Vec først

Se [encoder](https://github.com/zhihanyue/ts2vec/blob/main/models/encoder.py),
[dilaterte blokker](https://github.com/zhihanyue/ts2vec/blob/main/models/dilated_conv.py)
og [treningsmetode](https://github.com/zhihanyue/ts2vec/blob/main/ts2vec.py).
Ti skjulte residualblokker med bredde 64 og siste blokk med 320 ut,
to GELU-konvolusjoner per blokk, kjerne 3, dilasjoner 1 til 1 024.
Kompakt kontroll har fem skjulte blokker med 16 og siste med 128 ut.
Dropout 0,1. Tilfeldig overlapp 2 til L, to kontekster, individuell
tidsforskyvning, uavhengige masker med p=0,5 etter inngangsprojeksjon.
Lik instans- og tidskontrast, hierarkisk maksimum, start ved første nivå.
Les siste punkt i et avgrenset vindu. Mål direkte overlapp, synlighet og
gradient til skjult og faktisk input ved hver av de siste tolv posisjonene.
Bytt de sju første priskanalene ved t til verdien tolv steg før på 64 faste
isolerte vinduer per år. Rapporter endring i representasjon og U.

Én fast TRAIN-permutasjon, seed 20261225, egne stegfrø, FP32, B32, behold
siste delbatch. Ett gjennomløp, AdamW 0,001 og vektforfall 0,01, gjennomsnitt
fra initialisering gjennom hvert steg. Dette er GX1-budsjett med original
arkitektur. Samme utsnitt og masker for de fire 96-armene. 192 gir ny
utsnittslengde. FXMARKET legger til en lineær dekoder med vekt 1 på
gjennomsnittlig kvadratfeil for første sju priskanaler ved t, uten
plassering ved null spenn. Hele t skjules for denne oppgaven. Krev
gradient til dekoderen og null til skjult input. Ingen fremtidig fasit.

### Hele prisbanker og ressursgrenser

Gjenbruk filtre, sparsomme transformasjoner, terskler og skala i v1.
Verifiser opprinnelig projeksjon på hver rad før den utelates. Bruk alle
2 016 MultiRocket- og 512 HYDRA-felt fra GX1. Denne endringen isolerer
komprimering med eksisterende filterbudsjett. Maks 2 656 felt med T.
Én FP64-matrise per hode på maks 4,52 GB, 2 048 rader per arbeidsblokk,
64 kolonner per statistikkblokk, én BLAS-tråd. Ca. 6,45 GB for rå bankfiler
før komprimering og 2,45 GB for de tre TS2Vec-representasjonene.
593 GiB ledig ved registrering. Mål faktisk minne og tid per jobb.

## Kjøring, statistikk og avgjørelse

22 roller i rekkefølgen i `native_m5_h1_linear_host_v1.FAIR`. Hver får
egen kildekvalifikasjon, ny vertskontroll, låst engangsplan, preflight,
ny helkontroll, capped-kjøring, to arkiver og gjenlesing. Kun én om
gangen. 20 GiB, swap 512 MiB, ordinære temperatur-, effekt- og GPU-vakter.
870 s innen 900 s for audit, INITIAL, WARM, COLD, zero, pool, splus og
zplus. Øvrige 3 600 s innen 3 630 s. INITIAL på alle fem arkitekturer per
år med gradient på 16 384 jevnt fordelte tidligere rader. WARM to steg,
separat COLD reproduserer andre steg fra lagret første steg, også AdamW
og gjennomsnittsnett. Full fit fra start, 13 275 encodersteg per arm.
Ingen resultater åpnes for valg mellom trinn. Stopp ved feil i sporbarhet,
vert, budsjett, masker, tidsgrenser, kontroll, gradient eller gjenlesing.

Primært U-loggtap, forsøk minus kontroll, lavere er bedre. Samme fireukers
blokker innen år med frø 20261221 og 10 000 trekk. For 16 par brukes
Bonferroni, ensidig øvre 99,6875-persentil strengt under null og bedre U-Brier
mot både angitt kontroll og T1. Krev bedre U i 2024 og minst ett tidligere år.
Null toleranse for verre samlet seksutfallsloggtap, seksutfalls-Brier,
aktivitetens Brier, antall fangede opp, ned, vendinger og beholdte
fortsettelser samlet og i 2024. Minst 100 kjente og 100 valgte av hver
retning over minst åtte uker per side i begge armer. 400 000 trekk for
Holm innen hvert par ved 0,05/16, inntil 912 tester over 57 grupper,
to mål, to kontroller og fire perioder. Manglende støtte vises separat.
Forkast ved brudd på punktkrav eller påvist skade. Utilstrekkelig bevis
er UAVKLART. Teknisk gjennomføring gir ingen egen kandidatfullmakt.
