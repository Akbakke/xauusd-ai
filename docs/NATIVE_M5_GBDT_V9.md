# Er sikre varsler bedre når renten er enig? v9

28. desember 2026. Fortsetter [v8](NATIVE_M5_GBDT_V8.md). Bare retning, ingen handler.

**Status:** kjørt én gang 28.12. og talt på nytt med egen kode. **Renteregelen gjentok seg på år den aldri var prøvd på.** Om enighet gjør
modellen bedre, er fortsatt uklart. Kjøringen gjentas ikke.

## Hvilke priser er nye?

Brukeren ba 28.12. om å teste enigheten på nye priser.

- **Priser fra 1. juli 2026 brukes ikke.** Brukeren har forseglet dem. Modellen er dessuten alt prøvd der (v7), med bare 1 321 sikre varsler. Med samme andel
  som før gir det rundt 60 tilfeller av enighet, altså for få til å vise noe.
- **2012–2015 brukes.** MOVE er valgt på 2016–juni 2026 og har aldri vært prøvd før 2016. Renteregelen er funnet på de samme årene, og
  renten per fem minutter før oktober 2015 har aldri vært lest. Gullprisene fra 2012–2015 har vært med som læring i senere år, men ikke som prøve for noen av de to.
- Dette er altså eldre priser ingen av delene er valgt på. Det sier om sammenhengen er ekte, ikke om den lever i dag.

Tiårsnoten hentes én gang, 1. november 2011 til 30. september 2015, bare lesing, fra OANDAs øvingsserver: `configs/research/NOTES_M5_20261228_002.json`.

## Plan

- **Modellen:** MOVE på én time fra v3, uendret og uten rentefelt. Læres opp på nytt annenhver måned på alt siden 2010. Den har kortere historie her
  enn i 2018, og kan derfor være svakere.
- **Renteregelen:** `LEAD` fra spor 2, uendret. 15-minuttersregelen gjelder, og 30-minuttersregelen når den første er taus.
- Én kjøring. Kode: `gx1/setups/rate_agreement.py`. På 2018–juni 2026 gir den samme tall som v8 og spor 2.

## Krav

**Enighet**, begge trær samlet, de 10 % sikreste, alle varsler, etter hvor prisen sto en time senere, 95 % intervall, uker som blokker:

- **HELPS:** varslene der renten er enig, er over flaks og bedre enn de andre sikre varslene. Begge intervaller over null.
- **NO_HELP:** de er ikke bedre enn de andre.
- **UNCLEAR:** alt imellom, eller færre enn 200 slike varsler.

**Renteregelen alene**, som i spor 2 (1,0 H1-ATR, to timer), for 15 og 30 minutter:

- **REPEATS:** over flaks, 97,5 % intervall over null. **GONE:** ikke over flaks. **UNCLEAR:** alt imellom.

**Hva testen kan vise.** Regnet på 2018–juni 2026 på forhånd: er enighet verdt 2,7 poeng, som der, blir svaret HELPS omtrent én av tre ganger, NO_HELP
én av fjorten, og ellers UNCLEAR. Et uklart svar er derfor det mest sannsynlige, også om sammenhengen er ekte. Renteregelen alene har flere hendelser og
gir et klarere svar.

## Resultat, 2012–2015

### Enighet: UNCLEAR

| De 10 % sikreste, begge trær samlet | Varsler | Riktig % | Over flaks, poeng [95 %] |
|---|---:|---:|---|
| Renten er enig | 1255 | 60,1 | +10,1 [+6,6, +13,5] |
| Alle andre sikre varsler | 23201 | 57,9 | +7,9 [+6,4, +9,4] |
| Renten er uenig | 555 | 52,8 | +2,7 [−2,3, +7,6] |
| Renten er taus | 22646 | 58,0 | +8,0 [+6,5, +9,6] |
| Alle sikre varsler | 24456 | 58,0 | +8,0 [+6,5, +9,6] |

- Varslene der renten er enig, er **2,17 poeng bedre** enn de andre, men intervallet går fra −1,2 til +5,7. På 2018–juni 2026 var tallet 2,7.
  Samme retning og nesten samme størrelse, men ikke nok til å være sikker. Begge trær hver for seg peker samme vei (+1,8 og +2,5).
- **Modellen selv** traff 58,0 % på de sikre varslene, bedre enn de 55,0 % i 2018–juni 2026. Den er altså ikke bare tilpasset årene den ble valgt på, men den er
  blitt svakere med årene og strøk på juli–desember 2026.

### Renteregelen alene: REPEATS

| Regel | Hendelser | Riktig % | Over flaks, poeng [97,5 %] | 2012 | 2013 | 2014 | 2015 | Svar |
|---|---:|---:|---|---:|---:|---:|---:|---|
| 15 minutter | 4166 | 52,5 | +2,9 [+1,3, +4,6] | +4,0 | +2,1 | +2,8 | +2,9 | **REPEATS** |
| 30 minutter | 4068 | 52,5 | +2,9 [+1,2, +4,6] | +2,4 | +4,8 | +2,9 | +1,6 | **REPEATS** |

- Begge regler er over flaks i alle fire år, og litt sterkere enn i 2016–juni 2026 (2,2 og 1,7 poeng). **Dette er det første funnet i prosjektet som er
  bekreftet på år det ikke ble laget på.**
- Fordelen er fortsatt liten: 2,9 poeng tilsvarer rundt 0,06 R per handel. Kostnaden var rundt 0,1 R i 2016–2026. Netto R er ikke målt for 2012–2015.

### Forbehold

- Årene er eldre, ikke nyere. De viser at sammenhengen er ekte, ikke at den lever nå. I 2023 og 2024 var 15-minuttersregelen litt under flaks.
- Tiårsnoten har lik bud og salg i 2011 og 2012. De prisene er trolig laget i ettertid av leverandøren. Uten 2012 er bildet det samme.
- De nye notene er like timeprisene vi hadde fra før i alle 19 629 felles timer.
- Egen kode fant samme varsler, samme hendelser og samme treff i alle rader.
