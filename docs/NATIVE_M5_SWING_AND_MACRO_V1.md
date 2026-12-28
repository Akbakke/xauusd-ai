# Oppsett over dager, makroslipp og andre markeder v1

28. desember 2026. Brukerens ordre: tre spor uten maskinlæring. Gull 2016 til og med juni 2026. Priser fra 1. juli 2026 er
forseglet og leses ikke.

**Status:** alle tre spor er kjørt én gang 28.12. og regnet på nytt med egen kode. **Når tiårsrenten går først, følger gull etter litt oftere
enn ved flaks.** Det er den eneste regelen som besto kravene til retning, men fordelen er mindre enn kostnaden. Ingen regel tjente sikkert.

## Data vi har

| Hva | Lokalt | Kvalitet |
|---|---|---|
| Euro mot dollar | M1 bud og salg, 2003–juni 2026 | Klar til 15–120 minutter |
| Tiårsrente (`USB10Y`), sølv, yen, pund, kanadiske dollar | M5 bud og salg, oktober 2015–juni 2026 | Klar til 15–120 minutter |
| S&P 500 | H1 bud og salg, 2009–juni 2026 | For grovt til 15–30 minutter |
| Dollarindeks (DXY) | Bare Feds brede indeks, én gang i døgnet | Ikke DXY. Euro, yen, pund og kanadiske dollar er 92 % av DXY |
| US10Y, realrente, VIX | FRED, én gang i døgnet | Bare til dagsnivå |
| Makrokalender | Jobbtall, KPI, PPI, detaljsalg, BNP og Fed-møter 2009–juni 2026 | Klar |

Kalenderen er hentet fra ALFRED (St. Louis Fed) og federalreserve.gov, uten konto. Revisjoner innen ti dager er fjernet.
Datoene er sjekket mot gullprisen: M5-baren på slippet er 2–10 ganger så stor som samme minutt andre dager. Kalenderen sier
når tallet kom, ikke om det overrasket. Konsensustall er betalt og er ikke hentet.

## Spor 1: 1–20 dager

H4-barer fra 17:00 i New York. Handelsdøgnet snur 17:00 der. Trend opp: siste D1 lukket over EMA50, og EMA50 har steget i fem
dager. Alle regler er speilvendt for salg. Sperretid fem handelsdager per regel.

| Regel | Når | 2016–21 | 2022–24 | 2025–26H1 |
|---|---|---:|---:|---:|
| `DONCHIAN_10` | Første H4-lukk over høyeste siste 10 dager, med trenden | 112 | 65 | 36 |
| `DONCHIAN_20` | Samme, 20 dager | 95 | 52 | 29 |
| `DONCHIAN_50` | Samme, 50 dager | 69 | 39 | 21 |
| `PULLBACK_H4` | Trend, fra 1 H4-ATR over H4-EMA20 og ned til den, så H4-lukk over forrige topp | 186 | 93 | 47 |
| `PULLBACK_D1` | Samme mot D1-EMA20, fra 1 D1-ATR over | 88 | 54 | 22 |
| `COMPRESSION_H4` | H4-ATR blant laveste 25 % av 250, så en bar på 1,75 ATR som lukker ytterst | 126 | 54 | 16 |
| `COMPRESSION_D1` | D1-ATR blant laveste 25 % av 250 dager, så en dag på 1,5 ATR som lukker ytterst | 45 | 14 | 2 |
| `COMPRESSION_BREAK` | Mens D1 er stille, første H4-lukk ut av siste fem dager | 90 | 30 | 9 |

Utganger, i D1-ATR14:

- `FIXED`: stopp 1,0, mål 2,5, lukkes etter fem handelsdager.
- `CHANDELIER`: stopp 3,0 under beste pris, flyttes ved hvert H4-lukk, uten mål, lukkes etter 20 dager.
- `TIME`: stopp 1,0, uten mål, lukkes etter fem dager.

**Kostnad:** ekte bud og salg, 1 basispunkt glidning per markedsordre, stopp fylles på åpningen ved gap. Natt betales per
kalenderdøgn: styringsrenten pluss 2,5 % i året for kjøp, 2,5 % minus styringsrenten for salg. Satsene er antakelser, ikke
OANDAs egne.

**Flaks** er samme handel etter hvert eneste H4-lukk i epoken, samme retning. Gull steg mye, så et kjøp skal tjene uten evne.
Tallet er også gitt bare mot øyeblikk med samme trend, for å se om inngangen gir noe utover trendfilteret.

En regel med én utgang **HOLDS** når alle er sanne:

1. Minst 20 hendelser i hver epoke. Satt etter antallet, før utfallene. 150 er umulig på denne horisonten.
2. Positiv netto R i hver epoke.
3. Bedre enn flaks i hver epoke.
4. Bedre enn flaks over alle år med 99,79 % intervall (5 % delt på 24 forsøk), med måneder som blokker.

Retning etter fem dager og 2011–2015 oppgis ved siden av. Med så få hendelser kan bare en stor fordel bevises, rundt
0,3 R per handel. **Stryk betyr derfor ikke bevist, ikke at regelen er motbevist.**

### Resultat, spor 1

Netto R per handel etter alle kostnader. De 24 radene er alle forsøkene.

| Regel | Utgang | Antall | 2016–21 | 2022–24 | 2025–26H1 | Alle | 95 % intervall | Over flaks | 2011–15 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `DONCHIAN_50` | FIXED | 128 | +0,20 | +0,10 | +0,91 | +0,28 | +0,03 til +0,51 | +0,24 | +0,11 |
| `DONCHIAN_50` | CHANDELIER | 127 | +0,18 | +0,00 | +1,15 | +0,27 | +0,04 til +0,53 | +0,16 | +0,12 |
| `DONCHIAN_50` | TIME | 128 | +0,14 | +0,16 | +0,79 | +0,25 | −0,02 til +0,51 | +0,21 | +0,22 |
| `DONCHIAN_20` | FIXED | 175 | +0,11 | +0,04 | +0,37 | +0,13 | −0,08 til +0,35 | +0,11 | +0,04 |
| `DONCHIAN_20` | CHANDELIER | 174 | +0,12 | −0,08 | +0,80 | +0,17 | −0,03 til +0,37 | +0,07 | +0,08 |
| `DONCHIAN_20` | TIME | 175 | +0,01 | +0,09 | +0,29 | +0,08 | −0,14 til +0,30 | +0,06 | +0,14 |
| `DONCHIAN_10` | FIXED | 212 | +0,10 | +0,13 | +0,46 | +0,17 | −0,01 til +0,35 | +0,14 | +0,02 |
| `DONCHIAN_10` | CHANDELIER | 211 | +0,11 | −0,06 | +0,80 | +0,17 | −0,01 til +0,36 | +0,07 | +0,03 |
| `DONCHIAN_10` | TIME | 212 | +0,02 | +0,08 | +0,39 | +0,10 | −0,09 til +0,29 | +0,07 | +0,11 |
| `PULLBACK_H4` | FIXED | 325 | −0,10 | +0,25 | +0,57 | +0,10 | −0,04 til +0,24 | +0,08 | +0,02 |
| `PULLBACK_H4` | CHANDELIER | 323 | +0,06 | +0,09 | +0,63 | +0,14 | +0,01 til +0,28 | +0,06 | +0,06 |
| `PULLBACK_H4` | TIME | 325 | −0,11 | +0,20 | +0,62 | +0,08 | −0,06 til +0,23 | +0,06 | +0,07 |
| `PULLBACK_D1` | FIXED | 164 | −0,21 | −0,15 | +0,17 | −0,14 | −0,32 til +0,06 | −0,14 | +0,01 |
| `PULLBACK_D1` | CHANDELIER | 163 | −0,07 | +0,06 | +0,55 | +0,05 | −0,08 til +0,20 | −0,01 | +0,11 |
| `PULLBACK_D1` | TIME | 164 | −0,19 | −0,12 | +0,18 | −0,12 | −0,31 til +0,10 | −0,12 | +0,04 |
| `COMPRESSION_H4` | FIXED | 196 | −0,03 | +0,05 | +0,09 | +0,00 | −0,16 til +0,18 | +0,03 | −0,04 |
| `COMPRESSION_H4` | CHANDELIER | 195 | −0,07 | −0,08 | +0,46 | −0,03 | −0,16 til +0,11 | −0,06 | +0,03 |
| `COMPRESSION_H4` | TIME | 196 | −0,01 | +0,04 | +0,12 | +0,01 | −0,17 til +0,21 | +0,03 | −0,02 |
| `COMPRESSION_D1` | FIXED | 61 | +0,20 | +0,76 | +0,70 | +0,35 | +0,00 til +0,71 | +0,38 | +0,18 |
| `COMPRESSION_D1` | CHANDELIER | 61 | +0,06 | +0,28 | +0,87 | +0,14 | −0,08 til +0,37 | +0,11 | +0,13 |
| `COMPRESSION_D1` | TIME | 61 | +0,19 | +0,66 | +0,53 | +0,31 | −0,07 til +0,72 | +0,33 | +0,15 |
| `COMPRESSION_BREAK` | FIXED | 129 | +0,15 | +0,12 | +0,29 | +0,15 | −0,06 til +0,38 | +0,16 | +0,16 |
| `COMPRESSION_BREAK` | CHANDELIER | 129 | +0,22 | +0,06 | +1,24 | +0,25 | +0,07 til +0,44 | +0,20 | +0,18 |
| `COMPRESSION_BREAK` | TIME | 129 | +0,25 | +0,34 | +0,30 | +0,28 | +0,02 til +0,55 | +0,28 | +0,27 |

- **Ingen besto krav 4**, altså sikkert bedre enn flaks når det er gjort 24 forsøk. 10 av radene er dessuten for sjeldne.
- **13 av 24 tjente og slo flaks i alle tre epoker, og de samme 13 også i 2011–2015.** Flyttes alle signalene samlet til tilfeldige
  tidspunkt, 1 000 ganger, klarer vanligvis 2 det (8 ved 95 %, og 0,8 % av gangene minst 13). Denne prøven ble laget etter at
  resultatet var sett, og radene ligner hverandre. Den er et hint om at det finnes noe, ikke et bevis.
- **`DONCHIAN_50` med `FIXED`** er klarest: +0,28 R på 128 handler, 52 % i pluss, både kjøp (+0,30) og salg (+0,24). Uten de fem beste
  handlene +0,19. Prisen sto riktig vei etter fem dager i 60,9 %, mot 53,1 % ved flaks. Årene 2017, 2022 og 2023 tapte.
- **`COMPRESSION_BREAK` med `TIME`** ga +0,28 R på 129 handler, men bare 9 av dem i siste epoke.
- **Gulloppgangen er stor.** I 2025–juni 2026 tjente et kjøp etter et hvilket som helst H4-lukk +0,30 R med `FIXED`. Derfor teller tallet over
  flaks mer enn netto R. `CHANDELIER` ser best ut i netto R, men mye av det er oppgangen, og salgene tapte i alle tre Donchian.
- **Kostnad:** spread er 0,02–0,03 R per handel. Natt er i tillegg rundt 0,04 R i snitt for `FIXED`. Til sammen med glidning er det rundt 0,08 R, ikke
  0,01–0,02.

## Prøven på ti andre markeder

Et ekte trendmønster bør finnes flere steder enn i gull. De samme åtte reglene og tre utgangene kjøres uendret på sølv, platina, palladium,
kobber, to oljetyper, S&P 500, tiårsrenten, euro og yen, 2011–juni 2026, på H1 bud og salg. `gx1/setups/swing_panel.py`.

Låst før utfallene er lest: hovedforsøkene er de to beste fra gull, `DONCHIAN_50` med `FIXED` og `COMPRESSION_BREAK` med `TIME`. Et forsøk
**GJENTAR SEG** når det over alle ti markeder samlet har positiv netto R, slår flaks med hele 97,5 % intervallet (måneder som blokker, trukket
felles for alle markeder), og slår flaks i minst seks av ti markeder. Prisene er brukt i tidligere studier, men ikke med disse reglene.

### Resultat, ti markeder

| Regel | Utgang | Antall | Netto R | Over flaks | 97,5 % intervall | Bedre enn flaks | Gull på H1 |
|---|---|---:|---:|---:|---|---:|---:|
| `DONCHIAN_50` | FIXED | 1923 | +0,03 | +0,08 | −0,01 til +0,16 | 8 av 10 | +0,24 |
| `DONCHIAN_20` | FIXED | 2685 | −0,01 | +0,04 | −0,03 til +0,11 | 7 av 10 | +0,10 |
| `DONCHIAN_10` | FIXED | 3130 | −0,03 | +0,03 | −0,04 til +0,09 | 7 av 10 | +0,12 |
| `COMPRESSION_BREAK` | TIME | 2147 | −0,10 | −0,03 | −0,10 til +0,03 | 3 av 10 | +0,26 |

- **Ingen av de to gjentok seg etter kravene.** `COMPRESSION_BREAK` falt helt bort: den tapte i alle fire epoker. Tallet i gull var trolig flaks.
- **`DONCHIAN_50` med `FIXED` var nær.** Den slo flaks i åtte av ti markeder og i tre av fire epoker, men intervallet når så vidt under null, og netto
  R er bare +0,03. Et svakt trendmønster kan finnes, men det dekker knapt kostnadene. Gull alene (+0,24 over flaks) ser ut som et heldig utvalg.
- Kobber, olje, S&P 500 og renten mangler ekte spread i 16–21 % av timene. Kostnaden er derfor satt litt for lavt der.
- Egen kode fant de samme 1 928 hendelsene for `DONCHIAN_50` og samme R i alle ti markeder. Gull på H1 ga nesten samme svar som på M5.

## Spor 3: store bevegelser med og uten makroslipp

En bevegelse er over 2,2 H1-ATR på under tolv M5-barer. `NEWS`: et slipp kom inne i de tolv barene. `SAME_DAY`: et slipp kom
ellers samme handelsdøgn. `QUIET`: ingen slipp. `REVERSAL` er `PARABOLIC_22` fra skanneren, altså mot bevegelsen etter en
avvisning. `MOMENTUM` følger bevegelsen fra første bar over 2,2.

| Antall | 2016–21 | 2022–24 | 2025–26H1 |
|---|---:|---:|---:|
| REVERSAL, NEWS | 194 | 120 | 28 |
| REVERSAL, SAME_DAY | 236 | 132 | 58 |
| REVERSAL, QUIET | 1136 | 564 | 274 |
| MOMENTUM, NEWS | 202 | 139 | 37 |
| MOMENTUM, SAME_DAY | 300 | 154 | 67 |
| MOMENTUM, QUIET | 1369 | 688 | 332 |

Hypotesen har to deler: `REVERSAL` virker i `QUIET`, og `MOMENTUM` virker i `NEWS`. Hovedmålet er 1,5 H1-ATR hver vei innen én
time, der sporet ble funnet. Flaks, netto R og uker som blokker er som i skanneren. Hver del **HOLDS** når den har minst
20 hendelser per epoke, slår flaks og har positiv netto R i hver epoke, og slår flaks over alle år med 98,75 % intervall
(fire forsøk). Forskjellen `QUIET` minus `NEWS` oppgis med 95 % intervall.

Vendingen ble plukket ut på de samme årene. Selv et bestått `REVERSAL` i `QUIET` er derfor et spor, ikke et bevis.

### Resultat, spor 3

Grenser på 1,5 u innen én time. Epokene viser poeng over flaks.

| Vei | Gruppe | Antall | Riktig % | 2016–21 | 2022–24 | 2025–26H1 | Netto R | 95 % intervall |
|---|---|---:|---:|---:|---:|---:|---:|---|
| REVERSAL | NEWS | 342 | 53,8 | +1,0 | +8,6 | +5,3 | −0,024 | −0,117 til +0,066 |
| REVERSAL | SAME_DAY | 426 | 54,2 | −0,9 | +11,8 | +8,1 | −0,046 | −0,107 til +0,017 |
| REVERSAL | QUIET | 1974 | 53,1 | +2,0 | +4,4 | +6,1 | −0,059 | −0,086 til −0,029 |
| MOMENTUM | NEWS | 378 | 47,3 | −3,4 | −4,8 | +5,2 | −0,105 | −0,193 til −0,017 |
| MOMENTUM | SAME_DAY | 521 | 46,6 | −0,4 | −8,4 | −7,8 | −0,114 | −0,168 til −0,059 |
| MOMENTUM | QUIET | 2389 | 47,6 | −3,0 | −1,6 | −2,9 | −0,068 | −0,095 til −0,041 |

- **Hypotesen stemte ikke.** Bevegelser på nyheter fortsetter ikke: å følge dem traff 47,3 % og tapte. Vending virket minst like godt på nyheter
  som uten. Forskjellen `QUIET` minus `NEWS` er −0,7 poeng (−6,0 til +4,9), og på de tre andre målene −2,9 til −4,5 poeng.
- Vending uten nyheter slo flaks i alle tre epoker, +3,3 poeng samlet, også med 98,75 % intervall. Men **netto R er −0,06**. Fordelen er mindre enn
  kostnaden. Kalenderen gjør altså ikke sporet handlebart.
- Vending på og rundt nyheter i 2022–2024 så sterkt ut (+9 til +12 poeng), men 2016–2021 ga nær null.

## Spor 2: følger gull etter dollar, renter og sølv?

Prisene ble hentet 28.12. etter brukerens ja, én gang, fra OANDAs øvingsserver, bare lesing. Siste bar er i juni 2026.

- **Dollar** er en kurv med vektene fra DXY: euro 57,6, yen 13,6, pund 11,9 og kanadiske dollar 9,1. Svenske kroner og sveitserfranc mangler.
- **Rente** er tiårsnoten snudd. **Sølv** er tatt med fordi det var i hentingen.
- `LEAD`: driveren går over 1,5 ganger sin vanlige bevegelse på 15 eller 30 minutter. Vekten mot gull kommer fra de 20 handelsdagene før
  bevegelsen startet, og sammenhengen må være minst 0,1. Gull har gjort under halvparten av det vekten tilsier. Veien er resten.
- `DIVERGENCE`: dollar, rente og gull går samme vei over fire timer, alle med over halvparten av vanlig bevegelse. Veien er gulls.
- Sperretid to timer per regel. Flaks er samme måned, time i New York og retning, som i skanneren.

| Antall | 2016–21 | 2022–24 | 2025–26H1 |
|---|---:|---:|---:|
| Dollar leder, 15 min | 6981 | 3482 | 1859 |
| Dollar leder, 30 min | 7145 | 3607 | 1894 |
| Rente leder, 15 min | 6055 | 3737 | 1223 |
| Rente leder, 30 min | 6065 | 3683 | 1272 |
| Sølv leder, 15 min | 5165 | 2821 | 1491 |
| Sølv leder, 30 min | 5489 | 3000 | 1556 |
| Divergens, fire timer | 1184 | 900 | 623 |

**Låst før utfallene er lest.** Hovedmålet er 1,0 H1-ATR hver vei innen to timer. En regel **HOLDS** på retning når alle er sanne:

1. Minst 150 hendelser i hver epoke.
2. Bedre enn flaks i hver epoke.
3. Bedre enn flaks over alle år med 99,29 % intervall (5 % delt på sju forsøk), med uker som blokker.
4. Bedre enn alle øyeblikk i samme epoke der gull selv nettopp hadde gått like langt, med 95 % intervall. Ellers er det gulls egen
   bevegelse som virker, og ikke driveren.

Den **PAYS** når netto R er positiv i hver epoke, og over alle år med 95 % intervall. De andre grensene, riktig vei etter 15, 30, 60 og
120 minutter, og euro alene i stedet for kurven oppgis ved siden av og avgjør ingenting.

### Resultat, spor 2

Grenser på 1,0 H1-ATR innen to timer. Epokene viser poeng over flaks.

| Regel | Antall | Riktig % | 2016–21 | 2022–24 | 2025–26H1 | Alle | 99,29 % intervall | Netto R | Retning |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| Rente leder, 15 min | 11015 | 51,9 | +3,2 | +0,4 | +2,7 | +2,2 | +0,9 til +3,4 | −0,088 | **HOLDS** |
| Rente leder, 30 min | 11020 | 51,6 | +2,1 | +1,5 | +0,4 | +1,7 | +0,5 til +2,9 | −0,074 | **HOLDS** |
| Dollar leder, 15 min | 12322 | 50,5 | +0,4 | +0,4 | +2,1 | +0,6 | −0,5 til +1,8 | −0,105 | nei |
| Dollar leder, 30 min | 12646 | 50,8 | +0,7 | +1,1 | +1,3 | +0,9 | −0,3 til +2,0 | −0,094 | nei |
| Sølv leder, 15 min | 9477 | 49,7 | −0,9 | +1,3 | −1,5 | −0,3 | −1,7 til +1,1 | −0,117 | nei |
| Sølv leder, 30 min | 10045 | 49,8 | −0,1 | +0,5 | −1,6 | −0,2 | −1,5 til +1,1 | −0,109 | nei |
| Divergens, fire timer | 2707 | 48,4 | −3,5 | −0,8 | +0,2 | −1,8 | −4,3 til +0,7 | −0,116 | nei |

- **Renten består kravene til retning, både på 15 og 30 minutter.** Den slår også øyeblikk der gull selv hadde gått like langt, så det er ikke bare
  gulls egen bevegelse. Alle sju mål, fra 15 minutter til to timer, peker samme vei.
- **Den kan ikke handles alene.** Gull går i snitt 0,02–0,03 H1-ATR i riktig retning utover flaks. Kostnaden er rundt 0,1. Netto R er negativ for alle regler i alle epoker.
- **Dollaren** gir et svakere spor: rundt 2 poeng over flaks etter 30 minutter, som er borte etter en til to timer. Den strøk på hovedmålet.
- **Sølv** leder ikke gull. **Divergens** pekte feil vei: gull snudde oftere enn den fortsatte.

Sett etterpå, og derfor bare forklaring: fordelen finnes i kjøp og salg, og like mye når alle rentebarene er ferske. Den er nær null eller
under i 2020, 2023 og 2024 (15 minutter), og størst kl. 18–20 og 12–17 i New York. Leses renten fem minutter for sent, faller den fra 2,2 til 0,9 poeng.
Når dollar og rente peker samme vei, er 15-minuttersregelen 5,1 poeng over flaks på 797 hendelser, men fortsatt −0,04 R.

**Årene er brukt mange ganger før.** Kravet tar høyde for sju forsøk, ikke for alt som er prøvd i prosjektet. Renteregelen ble derfor prøvd på
2012–2015 samme kveld og gjentok seg, se [v9](NATIVE_M5_GBDT_V9.md).

## Kontroll

Egen kode bygget H4 og D1 på nytt og skrev alle åtte regler som enkle løkker. Alle 2 055 hendelser ble funnet igjen. Min telling
hadde én til, 3. januar 2011, før indikatorene har nok historie. Alle handler ga samme R på alle tre utganger. Alle 6 030 hendelser i spor 3 fikk samme gruppe, og bevegelsene ble funnet
og målt på nytt uten avvik. Kutt i de ekte prisene fire steder viste at ingen regel ser fremover.

I spor 2 fant egen kode alle hendelsene med samme retning i alle ni rader, og samme utfall og R. Unntaket er 6–27 hendelser per rad der begge grenser
ble nådd i samme bar. Dem hoppet egen kode over i treffprosenten. De nye M5-prisene for rente, yen og sølv er like timeprisene vi hadde fra før,
og klokken stemmer mot euro i alle fem.

## Bruk

    python -m gx1.setups.swing_scanner --count     # antall, uten utfall
    python -m gx1.setups.swing_scanner --out KJØREMAPPE
    python -m gx1.setups.macro --count
    python -m gx1.setups.macro --out KJØREMAPPE
    python -m gx1.setups.swing_panel --out KJØREMAPPE
    python -m gx1.setups.leads --count             # spor 2, uten utfall
    python -m gx1.setups.leads --out KJØREMAPPE

Ingen ordre, og ingen aktiv profil endres.
