# Går utbruddet videre, eller snur det? HOUR_BREAK_V1

Bestilt 2. januar 2027 («Trinn 2, der og da»). **Planen låses og legges på GitHub før noe utfall fra 2015 og senere er lest.** Resultatet føres inn nederst, og planen endres ikke etterpå.

**Ingen ordre, stopp, mål, lotstørrelse, spread eller penger.** Ingen priser fra 1. juli 2026 eller senere leses.

## Spørsmålet

Modellen fra Fase 1D sier når gull trolig kommer til å svinge mye. Den sier ikke hvilken vei. Her venter vi til gull faktisk har begynt å gå én vei i en slik time, og spør: **Kan det vi ser akkurat da, skille et utbrudd som går videre, fra et som snur?**

## Ordene

| Ord | Hva det er |
|---|---|
| **Målestokken** | snittet av H1-ATR de siste 20 handelsdagene, slik den var da timen begynte |
| **Urolig time** | en time der modellen `PLAIN` fra [PHASE_1D_V2](PHASE_1D_V2.md) ga høyere sjanse enn grensen for de øverste 15 % året før |
| **P0** | prisen da timen begynte |
| **Utbruddet (T)** | den første M5-stolpen i timen som slutter minst 0,4 ganger målestokken fra P0. T er når stolpen er ferdig, og P er prisen da |
| **Treff** | prisen går minst 1,2 ganger målestokken videre samme vei før den går 0,5 tilbake, regnet fra P og innen 60 minutter |
| **Snudde** | 0,5 tilbake kom først |
| **Alltid følge** | treffprosenten når man følger hvert eneste utbrudd. Det er tallet som skal slås |
| **Flaks** | hvor ofte det ville blitt treff om en mynt bestemte om hver av stolpene etter T gikk videre eller tilbake. Stolpene er like store som i virkeligheten |

## Valg som er tatt

1. **Varslene er de som ble lagret år for år i PHASE_1D_V2.** Den frosne modellen (`frozen_expansion`) har lært av alle årene fram til juni 2026. Brukt på de samme årene ville den kjent svarene.
2. **Grensen for topp 15 % er fra året før**, så den var kjent på forhånd. I 2011–2021 / 2022–2024 / 2025–juni 2026 er 14,8 / 15,7 / 15,5 % av timene over den.
3. **Gullprisen leses i M5, ikke M1.** Det er den låste regelen for retning. Ordreboken leses i minutter, som bestilt.
4. **60 minutter fra T er hovedmålet.** Bestillingen sier «resten av timen / 60 min». Med resten av timen får tidlige utbrudd mer tid enn sene, og da kan et filter vinne bare ved å velge de tidlige. Resten av timen vises ved siden av med samme prøve.
5. **Når en M5-stolpe når begge grensene, teller det som snudd.** Vi vet ikke hva som kom først. Hvor ofte det skjer, vises.
6. **Stolpen som åpner ved et slipp, hoppes over**, for den er de første fem minuttene etter slippet. Den siste stolpen i timen hoppes også over.
7. **Bare hele timer dømmes**, så ingen to utbrudd er de samme minuttene. Modellene får også lære av timene som begynner på halv.
8. **Flaks er lagt til.** Er stolpene store, når prisen 1,2 oftere uansett. Et filter som bare finner store stolpe, vil derfor se ut til å virke. I myntmarkedet nederst er det akkurat det som skjer.

Et vindu teller bare når den siste stolpen finnes og høyst én mangler. Det vet man først etterpå.

## Hva modellene får se

Alt er kjent ved T. Alt som har en retning, er snudd slik at pluss er samme vei som utbruddet.

| Gruppe | Felter |
|---|---|
| `BASE` | klokken i New York, hvor langt ut i timen, sjansen fra 1D-modellen, hvor høy H1-ATR er mot målestokken |
| `PRICE` | hvor langt fra P0, kropp mot hele stolpen, avvisningsveken, hvor stor stolpen er, hvor rett veien fra P0 var, hvor langt den var imot, timen før, og tick-volum mot det vanlige på samme klokkeslett (siste stolpe og hele veien fra P0) |
| `CONFIRM` | statsnoten (prisen på `USB10Y_USD`, som stiger når renten faller) og sølv: siste fem minutter og fra P0. Og hvor mange av de to som gikk samme vei som gull de siste fem minuttene |
| `BOOK` | ordreboken siste minutt og siste fem minutter: kjøp mot salg (delta), CVD-endring mot det vanlige, OFI, påfyll på beste pris foran og bak utbruddet, ventende kontrakter, volum, og absorpsjon |

**Absorpsjon** er mellom 0 og 1. 1 betyr at mange handlet samme vei som utbruddet uten at prisen flyttet seg. 0 betyr at prisen flyttet seg uten at noen måtte kjøpe (eller selge) den dit.

Noten finnes fra desember 2011, sølv fra oktober 2015 og ordreboken fra mai 2024. Handler der ingen vet hvem som tok initiativet (2,3 % av volumet), holdes utenfor. Et minutt med mer enn 20 % slike brukes ikke.

## Modellene

| Navn | Hva det er |
|---|---|
| `ALL` | **hovedmodellen.** LightGBM på `BASE`, `PRICE` og `CONFIRM` |
| `BASE` | LightGBM som bare ser klokke, sjanse og uro |
| `NO_PRICE`, `NO_CONFIRM` | `ALL` uten én av gruppene |
| `LINE` | en enkel formel (logistisk regresjon) på de samme feltene som `ALL` |
| `WIDE` | `ALL`, men lært av utbrudd i alle timer, ikke bare de urolige |
| `BOOK` | `ALL` slik den er, og små trær på ordreboken som lærer det `ALL` bommet på |
| `ROCKET` | `ALL` slik den er, og MiniRocket på de siste 15 minuttene av ordreboken. Med M5 ville 15 minutter bare vært tre tall |

- **Alltid framover i tid.** `ALL` og de andre læres på nytt hvert kvartal, bare av utbrudd som var ferdige minst fem døgn før. `BOOK` og `ROCKET` læres på nytt hver måned. Første varsel er fra 2013, og for ordreboken fra august 2024.
- **Valgt** er den tredelen modellen liker best. Grensen kommer fra modellens egne varsler de siste 12 månedene, så den var kjent ved T. Den krever 150 varsler, så de første månedene har ingen.
- For modellene gjelder tallene for 2011–2021 derfor bare våren 2013–2021. «Alltid følge» vises for hele perioden.
- Innstillingene er satt på forhånd, og ingenting tunes. HYDRA og CatBoost er ikke med.

**Enkle filtre** uten læring prøves også: noten samme vei, sølv samme vei, begge, kropp på minst 0,7, volum på minst 1,5 ganger det vanlige, og alle fire. For ordreboken, hele mai 2024–juni 2026: OFI samme vei, sterk CVD (minst én gang det vanlige), siste minutt samme vei (både OFI og CVD), lite absorpsjon (høyst 1/3), mye absorpsjon (minst 2/3), og OFI, sterk CVD og høyst halv absorpsjon sammen.

**Nøyaktig slik**, så en annen kan regne det samme:

- «Alle» er de dømte utbruddene der modellen hadde en grense, eller der filteret hadde feltene sine. Filteret «begge» og «alle fire» krever at både noten og sølv finnes. Filtrene på ordreboken krever at OFI og CVD finnes for både ett og fem minutter, og absorpsjon for fem. Alle seks dømmes altså på de samme utbruddene.
- Grensen for de valgte settes på nytt den første i hver måned (UTC). Et utbrudd er valgt når sjansen er over grensen, ikke lik den.
- Hver modell har sin egen grense, regnet av alle dens varsler for dømte utbrudd. AUC regnes på de utbruddene der alle modellene i samme tabell har et varsel, også før det finnes en grense (fra januar 2013). Forskjellen i treff mellom to modeller regnes der begge hadde en grense.
- Et ja for nr. 1 og 2, og for et filter, krever også at minst ti ulike uker i epoken har et valgt utbrudd som ble treff.
- Teller ikke det første utbruddet i timen, har timen ikke noe utbrudd.
- I filtrene er volumet det i stolpen som brøt ut. Noten, sølv og ordreboken gjelder de siste fem minuttene når ikke noe annet står.
- Ukene trekkes 2 000 ganger, og intervallet går fra 2,5 til 97,5 %. Åtte uker på rad er faste blokker fra den første uken i epoken med et utbrudd. Uker uten utbrudd hoppes over.
- Mai og november 2024 begynner den første i måneden (UTC), og det er T som avgjør.

**Tallene bak feltene:**

- Målestokken er snittet av H1-ATR over de siste 5 520 M5-stolpene som var ferdige. Grensen for topp 15 % regnes av alle timer i kalenderåret før, både hele og halve.
- Noten og sølv brukes bare når prisen er høyst ti minutter gammel. Bevegelsen deles på det vanlige for en M5-stolpe de siste 5 520 stolpene, ganger roten av antall stolper.
- Vanlig tick-volum er snittet av de siste 20 stolpene på samme klokkeslett i New York, uten stolpen selv (minst ti må finnes).
- Det vanlige for ordreboken er regnet over de siste 27 600 minuttene med handel, for vinduer på ett og fem minutter hver for seg. Et minutt er godt når det har handel, kjent kjøpspris og salgspris, og høyst 20 % volum med ukjent side. Av fem minutter kan ett være dårlig.

## Kravene

Alt regnes med enkeltuker og med åtte uker på rad trukket på nytt. **Et ja må holde på begge måter, og hele intervallet på 95 % må ligge over 0.** Nr. 1–5 må holde i **både** 2022–2024 og 2025–juni 2026. Nr. 6 og 7 gjelder november 2024–juni 2026.

| Nr. | Spørsmål | Ja betyr |
|---|---|---|
| 1 | Slår de valgte utbruddene det å alltid følge? | `ALL`: høyere treffprosent blant de valgte enn blant alle |
| 2 | **Er det mer enn store stolper?** | `ALL`: treff minus flaks er over 0 blant de valgte, **og** større enn blant alle |
| 3 | Gir det vi ser ved T, noe utover klokke, sjanse og uro? | `ALL` har høyere AUC enn `BASE` |
| 4 | Hjelper noten og sølv? | `ALL` har høyere AUC enn `NO_CONFIRM` |
| 5 | Hjelper pris og volum i utbruddet? | `ALL` har høyere AUC enn `NO_PRICE` |
| 6 | Hjelper ordreboken? | `BOOK` har høyere AUC enn `ALL`, og treffprosenten blant de valgte er også høyere (her teller tallet selv) |
| 7 | Hjelper de 15 siste minuttene i rekkefølge? | det samme for `ROCKET` |

**Bestått betyr at nr. 1, 2 og 3 alle er ja.** Ordreboken har sin egen dom: Den skiller bare utbrudd hvis nr. 6 er ja, og nr. 1 og 2 også er ja for `BOOK` i sin periode.

Et enkelt filter får ja bare når det slår «alltid følge» **og** flaks på samme måte som i nr. 1 og 2. Det er tolv filtre, så ett ja kan komme av flaks, særlig blant de seks på ordreboken, som bare har én periode.

AUC er hvor ofte et utbrudd som ble treff, fikk høyere sjanse enn ett som ikke ble det. 0,50 er ren gjetning.

## Det vi vet på forhånd

**Et nei er ventet**, og et ja er ikke et bevis, for årene er brukt før:

- [EXPANSION_V1](EXPANSION_V1.md): 17 utløsere med trenden fikk rett i 46–52 %, ikke bedre enn flaks.
- [PHASE_1C_V1](PHASE_1C_V1.md): etter brudd av gårsdagen og de siste 12 timene er det ikke vist at gull går videre oftere enn det snur.
- [BIG_MOVES_BOOK_V1](BIG_MOVES_BOOK_V1.md): ordreboken viste bevegelsen mens den skjedde, ikke før.
- [PHASE_1D_V2](PHASE_1D_V2.md): høy sjanse betyr også oftere store sving begge veier.

Det nye her er utvalget, øyeblikket og at ordreboken leses i de siste ett til fem minuttene.

## Hvor mye det er å måle på

Telt før låsingen, uten å se på utfall:

| | 2011–2021 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|
| Hele timer | 62 122 | 16 940 | 8 426 |
| Urolige timer | 9 191 | 2 662 | 1 304 |
| Utbrudd i dem | 8 620 | 2 569 | 1 240 |
| Utbrudd i uken | 15 | 16 | 17 |

Ordreboken finnes for 1 671 av utbruddene i urolige hele timer i mai 2024–juni 2026.

**Så små forskjeller kan prøven se**, omtrent fire av fem ganger i én epoke. Regnet fra bredden på intervallene i myntmarkedet:

| | 2022–2024 | 2025–juni 2026 | Ordreboken, nov. 2024–juni 2026 |
|---|---:|---:|---:|
| Nr. 2, treff minus flaks hos de valgte mot alle | 3 poeng | 4 poeng | 4 poeng |
| Nr. 3, AUC mot `BASE` | 0,021 | 0,030 | |
| Nr. 6, AUC mot `ALL` | | | 0,043 |

Et ja krever begge epokene, så en forskjell av denne størrelsen blir bare funnet rundt to av tre ganger. Mindre forskjeller kan finnes uten at prøven ser dem.

## Generalprøven

**2011–2014** (`/home/andre2/GX1_RUNS/HOUR_BREAK_V1_DEV_20270102_005`): hele løypa er kjørt på priser fra før 2015, uten ordrebok. Dette er ikke et resultat.

- Av 3 138 utbrudd ga 22,1 % treff. Flaks ga 22,3 %.
- `ALL` valgte 354 av 1 290 utbrudd fra våren 2013 til og med 2014. Treffprosenten var 24,6 mot 19,8 % for alle, +4,7 poeng [+0,7, +8,9]. Flaks ga 26,0 % for de samme utbruddene, så løftet kom av store stolper.

- Et eget kontrollprogram, skrevet fra denne planen av en som ikke har sett koden, fant de samme 39 161 utbruddene og de samme svarene, feltene og tabellene. Sølv og ordreboken finnes ikke før 2015 og kan først sammenlignes etter kjøringen.

**Myntmarkedet** (`HOUR_BREAK_V1_DEV_20270102_004_COIN`): alle årene er kjørt med ekte stolper, men et myntkast har bestemt hvert svar. Ingen ekte utfall er lest.

- **Nr. 1 ble ja, nr. 2–7 ble nei, og alle tolv filtrene ble nei.** `ALL` «løftet» treffprosenten fra 22,5 til 26,8 % i 2022–2024 og fra 22,7 til 25,9 % i 2025–juni 2026, uten at det var noe å finne.
- Kastes svarene 200 ganger på nytt, er løftet hos `ALL` 4,6–5,3 poeng i snitt. Treff minus flaks, de valgte mot alle, er da 0,1–0,2 poeng. Målet er altså ikke skjevt.
- **Derfor er nr. 1 alene verdiløst.** Et løft på rundt fem poeng over «alltid følge» er det man får helt uten å vite noe om retningen.

**Et plantet tegn** blir funnet: Testene legger et tegn i statsnoten, og da blir nr. 1–4 ja. Uten det blir alt nei. Testene ødelegger også alle priser etter T og ser at ingen felter flytter seg.

## Kjøring

```
O=/home/andre2/GX1_RUNS/HOUR_BREAK_V1_20270102_001
scripts/gx1_capped_run.sh --class producer --mem 14G -- .venv/bin/python -m gx1.studies.hour_break_v1 --run $O
```

Kjøres én gang fra den låste koden. Stopper den av tekniske grunner, føres årsaken inn her, og den kjøres på nytt uten endringer. Etterpå regnes hovedtallene på nytt fra råfilene med egen kode, av en som ikke har sett denne koden.
