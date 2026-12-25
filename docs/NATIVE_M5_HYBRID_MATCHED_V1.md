# GX1 XAUUSD – ti parede endringer etter hybrid v1

Låst 25.12.2026 før ny utstedelse. Kilde for opprinnelig kontroll er
`8c57fb960`, [v1-design](NATIVE_M5_HYBRID_V1.md) og [resultat](NATIVE_M5_HYBRID_RESULTS_V1.md).
Verifisert HYBRID_CHECK 001 slutter i `db71b84a0d0432c1be55fc08d0043fc0d55d0f228dbea18e940421d15d6057a1`.
V1 er avvist. De samme årene brukes til metodeutvikling. Et funn her
vil kreve en egen senere kontroll. TEST, DEV, handel og oppskalering stengt.

## Felles grunnlag

Bruk HYBRID_M5.npz og T75-mål med frosne klokker. For hvert av årene 2022–24
brukes henholdsvis 70 590, 141 736 og 212 420 modne TRAIN-rader fra 2021
frem til strengt før årsskiftet minus 24 timer. Alle 70 881, 70 684 og
70 943 utstedelser før fasit. 203 187 komplette timer, hvorav 82 796
entydige. Vekting har bare 2023–24 aktive med 135 447 / 54 868. Forhåndstrening
bruker alle kvalifiserte prefiksrader uten fasitfilter. Kildeplan, UTC,
kolonnekontrakt, SHA-256 og publiserte byte kontrolleres i hver plan.

Behold de fem v1-oppgavene, den betingede loven, støtte og maskene.
Felles regularisert logistisk avlesning fra null, Jeffreys-grunnrate,
L2 0,25, maksimalt 50 L-BFGS-B-steg, minst 100 per klasse i 8 uker
hver og flere rader enn felt. J i 2022 bruker reserve. Frosne T0, T1,
S0, S, MultiRocket, HYDRA, R og vektene i v1 bevares. Ingen indikator,
Transformer-vekt eller normalisering i T endres. Øvrige oppgaver i GX1
står uendret. Ingen ny tids- eller økonomimodell.

## Én endring per rad

| Forsøk | Kontroll | Én forskjell |
|---|---|---|
| mxend | hys | Begge kontrastutsnitt slutter ved siste M5 |
| mxpool | hys | Samme fryste nett, middel av maksimum over 1, 12 og 96 kodede punkter |
| mxlong | hys | Nytt gjennomløp av samme historikk med opprinnelig plassering |
| mxtwo | mxlong | Endepunktet ved likt budsjett, to gjennomløp |
| mxtwo | mxend | Ett ekstra gjennomløp ved fast endepunkt |
| mxmr | hymr | PCA64 i MultiRocket |
| mxhd | hyhydra | PCA64 i HYDRA |
| mxgate | hyregime | 12 regimegrupper erstatter fire kontinuerlige koordinater |
| mxgate | hyconst | Samme prognoser og tapsfunksjon, tillat regimeledd |
| mxbias | hyt1 | Fritt konstantledd i U ved samme helningsstraff |

Alle testes også mot T1. Ingen kombinasjon av utvalgte vinnere, rangering
for ny trening, nytt startfrø eller ny terskel. Hvert par holder fast data,
avlesningsfamilie og beregningsbudsjett med unntak av den angitte endringen.
Tidsforsøkene måler varighet separat. De fire spørsmålene er om de siste
stolpene, en mindre tapsbringende komprimering, spesialisering eller
grunnnivået gir bedre retningsinformasjon.

### TS2Vec

Bruk v1s ti kausale kanaler fra de siste 96 avsluttede M5-stolpene,
seed 20261225, 16 skjulte felt, dilasjoner 1/2/4/8/16 og 128 utganger.
Identiske sekvenslengder, overlapp 16/32/48, permutasjoner og parede
maskedrag, 50 % synlig, hierarkisk tap halvparten tids- og halvparten
instanskontrast. Begge overlapp ender ved t. Kontekst kommer før overlappet.
AdamW 0,001, vektforfall 0,01, batch 32. Frys nettvektene før avlesning.
Ved to gjennomløp rekonstrueres AdamW med et eksakt første gjennomløp.
Stopp før videre trening ved ulik SHA for nettvektene. Andre permutasjon
bruker seed + 1 og fortsetter stegnummereringen. Ingen gjenbruk av
WARM-vekter i fit. Kjør INITIAL, gradient, WARM og separat COLD først.

Mål per utsnitt og posisjon t−11 til t direkte dekning, synlige verdier,
gradient til representasjonen og til selve inngangen. Tell vanlig kontekst
separat fra direkte kontrast. Kontrollér tap og gradient i første og siste
blokk. Sammenlign 64 jevnt fordelte prognoser per år etter erstatning av
sju priskanaler ved t, t−1, t−5 eller t−11 med verdien tolv stolper tidligere
i det samme vinduet. Ingen klokke eller maske endres. Registrer endret
representasjon og absolutt U-endring over 1e−12. Dette måler påvirkning.
Prediktiv verdi avgjøres av senere utfall.

### Bankene, regimene og U

Bruk frosne filtre, terskler og skalaer, kontroller v1-projeksjon på nytt.
Bruk FP64 TRAIN-kovarians i blokker på 2 048, 64 ledende ortogonale akser per
bank uten hvitning, behold sparsomme nuller. Ingen ny bred designmatrise.
Effekt måles separat for 2 016 og 512 kildefelt. Syntetisk 2 049 + 67 tok
4,55 og 1,40 s med samlet maksimal RSS ca. 507 MiB.

Fast regime ved siste lukkede H1. Kryss av trendstyrke under 0,25, fra 0,25
til under 0,5, ellers opp/ned etter fortegn over 12 H1, med relativ ATR i
basispoeng mot median av 120 tidligere H1 (under 0,8, over 1,25, ellers
normal). Ett aktivt felt av tolv, samme TRAIN-standardisering og softmax
med L2 0,01 på tidligere fryste utstedelser med modne U-utfall.
2022 lik vekt. Kontroller i 2023–24 også faktisk bidrag til U, proporsjonalt
med vekt ganger sannsynligheten for entydig utfall. Rapporter fordeling
inkludert andel over 95 %, per måned og gruppe. Endre kun konstantleddet
som er tillatt i U-avlesningen av T1, med samme opprinnelige prior som
utgangspunkt og ny tilpasning av U. Krev eksakt reproduksjon av T1 først
og identiske A/J/Ropp/Rned. Del opp andel opp i tidligere grunnrate,
sannsynlighetsforskyvning og effekten av 0,5-grensen.

## Stoppkriterier og bevis

Bruk differanse forsøk minus kontroll. Primærmål er betinget loggtap U.
Fireukersblokker innen år, seed 20261221, 10 000 felles trekk. Rapportér
tosidig 95 % og krev ensidig øvre 99,5-persentil under null (Bonferroni
for ti par). Krev også bedre U-Brier, lavere U-loggtap i 2024 og et
tidligere aktivt år. Ingen toleranse for svekket seksklassetap eller
seksklasse-Brier, aktivitets-Brier, riktige opp eller ned, fangede
vendinger eller beholdte fortsettelser samlet og i 2024. Samme krav mot
T1. Bruk eksisterende støttekrav fra blokkprotokollen. Holm innen
hvert par med nivå 0,005, 200 000 trekk, opptil 912 tester over 57
grupper, perioder, to tap og begge kontroller. Manglende støtte synlig,
p=1 ved manglende test. Dokumentert skade stopper. Manglende nødvendig
støtte gir UAVKLART, kravbrudd gir AVVIST, ellers usikker grense gir
UAVKLART. PASS tillater bare separat vurdering. Vis aktivitet og øvrige
oppgaver ved å erstatte U med tidligere grunnrate. Feiloverlapp, S0,
bidrag ved fast 50/50 med T1, sannsynligheter over prior, orden, måneder
og grupper er diagnostiske. Ingen utvelgelse fra dem.

Én separat engangsplan per rolle i rekkefølgen i `boot.MATCHED`.
20 GiB, 512 MiB swap, alle eksisterende CPU-, GPU-, verts- og
temperaturvakter. 3 600 s modell og 3 630 s total for tre TS-fits,
bankene og mxscore. Øvrige 870 / 900 s. Tidligere én TS-runde 738 s,
opprinnelige banker 946 / 370 s. To TS-runder og ny kovarians forventes
å holde innen grensene. 13 275 eller 26 550 TS-steg, opptil 750
avlesningssteg per rolle. 100 steg for mxgate og 150 for mxbias.
Stopp ved avvik, aldri relanser en brukt plan. Gjenles hver fil og hvert
arkiv. Kontroller maskene, sannsynlighetsloven, tapene og de parede
intervallene uavhengig. Modeller og rådata forblir lokale.
