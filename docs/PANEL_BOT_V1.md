# Én bot på elleve markeder v1

26. desember 2026. Brukerens ordre: gå gjennom hele prosjektet, prøv det som kan
forbedre det, og finn et oppsett som er godt nok til å ta handler.

**Konklusjon.** Boten er **lagt bort og ikke godkjent for handel**. Den besto kravene på gamle
priser, men strøk på nye priser to ganger: −4,2 % fra 1. juli til 9. oktober 2026 og −2,3 % fra
10. oktober til jul. Den strengere utgaven strøk også. Ingen ordre er sendt.

## Hva gjennomgangen viste

- Retning finnes i alle elleve markeder. De sikreste varslene traff 57–66 % på fire timer.
- Den gamle regelen, handle når modellen er sikker, tapte likevel. Fordelen på fire
  timer var 0,075 av grensen og spreaden 0,071 i de billige markedene.
- Boten må derfor velge etter forventet bevegelse minus kostnad.

## Oppsettet

- **Markeder:** gull, sølv, platina, palladium, kobber, to oljer, S&P 500, tiårs
  statsrente, euro og yen. Lukkede timepriser fra OANDA siden 2009.
- **Modell:** beslutningstrær lært på alle markeder samtidig, hver rad også speilvendt.
  50 indikatorer fra markedet selv og seks om hva de andre ti tilsier.
- **Mål:** hvor langt prisen går de neste tolv timene, målt i ATR.
- **Inn:** når forventet bevegelse er over tre spreader pluss finansiering, men ikke
  kl. 16–19 New York. **Ut:** når forventningen snur. Lik daglig risiko per handel.

Oppsettet ble valgt blant 24 på 2016–2021 og prøvd én gang på 2022–2026H1.

## Resultat etter spread og antatt finansiering

Risikoenheter per år. Én enhet er omtrent én normal dagsbevegelse i én posisjon.

| Periode | Rolle | Per år | Sharpe | Uten markedsdrift, 95 % |
|---|---|---|---|---|
| 2016–2021 | valgt her | +42 | 1,96 | +40 [+20, +61] |
| 2022–2026H1 | prøvd én gang | +33 | 1,35 | +32 [+9, +58] |
| 2013–2015 | ikke brukt før | +51 | 1,94 | +43 [+16, +68] |

På en konto med mål om 10 % svingning i året, 2017–2026H1:

| | Vanlig spread | 50 % høyere spread |
|---|---|---|
| Gevinst i året | 15,6 % | 11,3 % |
| Største fall | 17,7 % | 19,6 % |
| Verste måned | −6,6 % | −7,0 % |
| Måneder med pluss | 69 % | 65 % |
| År med tap | 2023 (−4,3 %) | 2020 (−3,8 %) og 2023 (−7,2 %) |

Omtrent 1 330 handler i året, 50 % med gevinst, median åtte timer. Marginen er vanligvis
4 % av kontoen og på det høyeste 39 %.

## Forsøk på å knekke det

- Alt etter juni 2024 slettet, alle felt og modellen laget på nytt: samme prognoser.
- Egen opptelling handel for handel med bud og salg: 400,9 mot studiens 401,7.
- Handel én og to timer for sent: 34 og 32 per år i 2022–2026H1. Fire timer: 23.
- Nesten alle naboer med tolv og 23 timer ga også pluss i begge perioder. 69 og 115
  timer var svake eller negative i 2016–2021.
- Samme posisjoner flyttet i tid: slo alle 300 kopier i begge prøveperiodene.
- Uten gull: +25 per år i 2022–2026H1.
- Et nevralt nett ga nesten samme gevinst, +42 og +31. Sammen med trærne ga det
  ikke mer, så trærne beholdes. En lineær modell var for svak.
- Den første studien utelot søndag kveld ved en feil. Tallene her har den med.

## Prøvd og forkastet

- Gulloppskriften på alle markeder: ingen av fire tester besto.
- Trend over én til tolv måneder: 7,8 % per år før kostnad, 2,3 % etter, usikkerhet
  under null. Dobbelt kostnad ga tap.
- Transformer på elleve markeder: skrevet, men ikke kjørt. Kjørevakten har ikke
  godkjent den for skjermkortet.

## Svakheter

- Kjøp ga nesten alt i 2022–2026H1: +0,040 mot +0,007 per salg.
- Den beste prosenten av handlene i 2022–2026H1 var like mye verdt som hele gevinsten.
- 2022–2026H1 er brukt i andre studier. 2013–2015 er eldre marked.
- 24 oppsett ble prøvd, etter mange tidligere studier på gull.
- Finansieringen er antatt, ikke OANDAs satser. Glidning, avviste ordre, minste
  ordrestørrelse og nyheter er ikke med. S&P-utbytte er grovt anslått.
- OANDAs historiske priser kan avvike fra det en konto faktisk får.

## Tåler den virkelige forhold?

Kravet for «godt nok til et lite forsøk» ble låst på forhånd og er bestått: pluss i alle
tre perioder under samlet stress, og minst 95 % sjanse for at resultatet er bedre enn
det beste av 24 verdiløse oppsett. Det erstatter ikke nye priser.

Risikoenheter per år:

| | 2013–2015 | 2016–2021 | 2022–2026H1 |
|---|---|---|---|
| Vanlige kostnader | +51 | +42 | +33 |
| Dobbel spread | +14 | +19 | +17 |
| Dobbelt finansieringspåslag | +46 | +39 | +29 |
| Alle ordre én time sent | +44 | +38 | +34 |
| Alt samtidig | +2 | +11 | +14 |

- **Spreaden er det som kan felle boten.** Dobles den, forsvinner om lag halvparten av
  gevinsten eller mer. Under samlet stress er 2013–2015 nesten null.
- **Flaks:** 99,3 % mot 24 oppsett og 87,7 % mot 1 000. Under samlet stress er det ikke
  lenger skilt fra flaks (17 %).
- **Konto:** med hele enheter ga 10 000 dollar 11,7 % i året i 2022–2026H1, 5 000 ga
  10,8 % og 1 000 ga 8,6 %, mot 12,5 % uten avrunding. OANDAs minste størrelser er ikke sjekket.
- **Stoppgrense:** med vanlige kostnader falt bare ett av tjue simulerte år mer enn
  11,4 %. Målt spread over 1,5 ganger den antatte, eller et større fall enn dette,
  er grunn til å stoppe og se på boten på nytt.
- Simulert sjanse for tap: 12 % i et halvår og 5 % i et år. Under stress 41 % og 37 %.

## Strengere utgave mot høy spread

Åtte utgaver, valgt på 2016–2021 med dobbel spread. Valgt ble krav om fire spreader i
stedet for tre. Den **består ikke** og erstatter ikke boten.

| Sharpe | 2013–2015 | 2016–2021 | 2022–2026H1 |
|---|---|---|---|
| Dagens bot, dobbel spread | 0,55 | 0,89 | 0,68 |
| Fire spreader, dobbel spread | 0,86 | 1,19 | 0,98 |
| Dagens bot, vanlig spread | 1,94 | 1,96 | 1,35 |
| Fire spreader, vanlig spread | 1,92 | 1,89 | 1,43 |

Forbedringen har 95 % intervall [−0,4, +10,3], altså så vidt ikke sikker. Alle åtte
utgavene ga pluss i alle tre periodene, også med dobbel spread. Periodene er nå brukt
flere ganger. Flere valg på de samme årene gir lite ny kunnskap.

## Fryst bot

`/home/andre2/GX1_RUNS/PANEL_BOT_V1_20261226`, lært på alt før 1. juli 2026. Den
gjenskaper de lagrede prognosene for 2026. `decide` gir ønsket posisjon per marked, men
sender ingen ordre og henter ingen priser. Endre ikke de fire kildefilene i manifestet.

## Prøven på forseglede priser

Brukeren sa «Ja, prøv den» 26. desember 2026. Kravet er låst og pushet før prisene leses.
Perioden er 1. juli til 9. oktober 2026. Se planen i `gx1/audit/panel_bot_test_v1.py`.

- **Ødelagt:** svakere enn det én av tjue like lange perioder ga i 2022–2026H1, eller
  tap samtidig som prognosene peker feil vei.
- **Bestått:** gevinst, prognoser som peker riktig vei, og bedre enn 80 % av kopier der
  posisjonene er flyttet i tid.
- **Uklart:** alt annet. En like god bot som før taper i omtrent én av fire slike
  perioder, så bestått er støtte og ikke bevis.

**Avbrutt forsøk.** Første kjøring ble stoppet av brukeren etter at kravet var pushet i
`c95d9109c`. Mappen `PANEL_BOT_TEST_20261226_001` ble laget, men er tom, og ingen tall
ble vist eller lagret. Fullføringen brukte samme kode, priser og krav og skrev til `_002`.

### Resultat: ødelagt

Kjørt én gang 27. desember 2026. Bevis: `GX1_RUNS/PANEL_BOT_TEST_20261226_002`.

| | Målt | Krav |
|---|---|---|
| Gevinst, risikoenheter | −10,9 | ødelagt under −9,9 |
| Prognoser mot utfall | +0,025 | over 0 |
| Bedre enn flyttede kopier | 48,6 % | minst 80 % |

- Kontoen falt 4,2 %, og største fall var 5,9 %. 458 handler på 74 dager, 41 % av dagene i pluss.
- Boten var ikke bedre enn de samme posisjonene flyttet i tid. Valget av tidspunkt ga
  altså ingenting i denne perioden.
- Kjøp ga +9,9 og salg −20,8. Brent alene ga −11,3, de ti andre til sammen +0,4.
  Gull ga −0,8. Dette er sett etterpå og gir ikke grunn til å fjerne salg eller olje.
- Juli −10,8, august +1,4, september −5,1, oktober +3,6.
- Høy spread er ikke forklaringen: den var lik eller lavere enn i første halvår i nesten alle markeder.
  Målt mot ATR var den opptil en tredel høyere i noen. Med alt stress samtidig −23,7.
- **Marginen var liten.** 5,4 % av alle like lange perioder i 2022–2026H1 var like dårlige
  eller verre. Egen kontroll med to ukers blokker og med faktiske perioder satte grensen
  til −11,1 og −11,5, og da ville dommen blitt uklar. Kravet var låst, så dommen står. Ingen av dem ville gitt bestått.

**Hva det betyr.** Fjorten uker kan ikke alene vise at boten aldri virker, men støtten den
trengte, uteble. Gevinsten på gamle år kan ikke lenger brukes som forventning. Perioden er
nå sett og kan ikke gi en ny urørt prøve, heller ikke for en endret utgave av denne boten.
Et nytt svar krever priser etter 9. oktober 2026, over lengre tid og med krav låst først.

## Andre prøve, på priser fra 10. oktober 2026

Brukeren sa ja 27. desember 2026 til å hente OANDA-priser for de elleve markedene fra
10. oktober til i dag, kun lesing. Kravet er låst og pushet før prisene hentes. Se planen i
`gx1/audit/panel_bot_second_test_v1.py` og manifestet
`configs/research/OANDA_PANEL_PRICES_20261227_001.json`.

- To oppsett prøves, ikke flere: dagens bot (tre spreader) og den strengere (fire). Trærne er de samme.
- **Støttet:** gevinst etter kostnader, prognoser som peker riktig vei, og bedre enn 90 % av
  kopier flyttet i tid. Dagens bot må også ha pluss for begge prøvene samlet.
- **Strøket:** null eller tap, eller svakere enn halvparten av kopiene. **Uklart:** alt annet.
- Blir ingen av dem støttet, legges disse trærne bort og justeres ikke mer. Støttet er ikke bevis
  etter en prøve som strøk.
- Elleve uker er kort. En like god bot som før ville tapt i omtrent én av fire slike perioder.
- Prisene fra juli til oktober brukes bare som historikk for indikatorene.

### Resultat: begge strøk

Kjørt én gang 27. desember 2026. Bevis: `GX1_RUNS/PANEL_BOT_SECOND_TEST_20261227_001`.

| | Tre spreader | Fire spreader |
|---|---|---|
| Gevinst, risikoenheter | −6,1 | −3,6 |
| Konto | −2,3 % | −1,4 % |
| Bedre enn flyttede kopier | 52,8 % | 61,9 % |
| Handler | 468 | 363 |
| Sammen med første prøve | −17,0 | ikke målt |

- **Prognosene så ikke retningen.** 49,2 % pekte riktig vei tolv timer fram, og 50,7 % av de
  sikreste. Sammenhengen med utfallet var −0,014.
- I første prøve var salg svakest, i denne var kjøp svakest. Det finnes altså ingen side som bare
  kan fjernes. Olje og kobber tapte mest, gull og yen ga pluss. Det er sett etterpå og er ikke et nytt oppsett.
- Fordelen var tynn også på gamle priser. Halvår for halvår i 2016–2026 traff alle prognosene
  50,5–52,8 %, og de sikreste 50,5–58,1 %.
- Så svak sammenheng over 25 uker ville kommet i omtrent 5 % av tilfellene hvis boten var like god som i
  2022–2026H1. Enten har markedet endret seg, eller så var gevinsten på gamle priser delvis flaks.
- Egen opptelling handel for handel med bud og salg ga −5,2 og −2,7 før finansiering, mot −6,1 og
  −3,6 etter. Statsrenten hadde ikke priser etter 4. desember, men boten handlet den ikke.

**Følge, låst på forhånd:** disse trærne justeres ikke mer. Prisene fram til jul 2026 er brukt
for denne boten.
