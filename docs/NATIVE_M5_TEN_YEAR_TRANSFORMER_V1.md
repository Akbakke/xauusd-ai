# Transformer på ti år, v1

27. desember 2026. Brukerens ordre: tren transformer på ti år med 30 epoker og tidlig stopp,
uten GC og lignende, 2015 til 2025, med validering og test i 2026.

**Status:** ferdig. **Strøket** på april–juni 2026, lest én gang.

## Oppsett, låst før trening

- **Data:** bare gullets egne M5-priser. Ingen GC, andre markeder eller makro.
- **Trening:** 2015–2025. **Validering:** januar–mars 2026. **Test:** april–juni 2026, lest én
  gang. Prisene fra 1. juli 2026 leses ikke.
- **Spørsmål:** hvilken side kommer først, 0,75 H1-ATR innen én time eller 1,5 innen fire.
  Fire timer avgjør, fordi bevegelsen er større mot spreaden.
- **Tre utgaver, to startpunkter hver:** ASKED er den tidligere transformeren med 0,84 millioner
  vekter. CALM lærer også markedet speilvendt, med mer demping og mindre steg. LARGE er CALM
  med 14,4 millioner vekter, åtte lag og bredde 384. Lavest valideringstap testes. LARGE ble
  lagt til før noen trening, fordi brukeren ba om en stor og grundig trening.
- **Inngang:** 64 chartbarer fra hver tidsramme (M5, M15, H1, H4, D1), den siste under dannelse, og 61 tall som sier hvor
  markedet står, blant annet nivåer, trend, ATR og tid på døgnet.
- **Tidlig stopp:** når valideringstapet ikke er bedre på fem epoker. Beste epoke beholdes.
- **Målestokk:** trærne fra versjon 2, lært på de samme radene.
- **Bestått:** de 10 % sikreste over fire timer treffer over 50 % med 95 % intervall over uker, ikke
  dårligere enn trærne, og handlene gir pluss etter spread og finansiering og mer enn
  tilfeldige innganger. **Strøket:** ingen rangeringsevne eller tap. **Uklart:** ellers.

Den forrige transformeren var best etter tre av tolv epoker og pugget etterpå. April–juni er
bare tre måneder og er brukt til å måle andre modeller. Bestått åpner en prøve på senere
priser, ikke handel.

## Første trening, på rullende barer

«M15», «H1», «H4» og «D1» var de siste 3, 12, 48 og 276 M5-barene, ikke barene på chartet.
Tapet på januar–mars 2026 (myntkast er 0,6931):

| Utgave | Startpunkt 1 | Startpunkt 2 | Best etter epoke |
|---|---:|---:|---|
| ASKED | 0,6845 | 0,6880 | 1 og 1 |
| CALM | 0,6855 | 0,6874 | 5 og 1 |
| LARGE | 0,6881 | ikke kjørt | 1, stoppet etter 4 |

LARGE ble stoppet da brukeren valgte ekte chartbarer. Disse modellene testes ikke.

[Kontrollene](../gx1/audit/ten_year_inputs_check_v1.py) regner inngang, fasit og oppdeling ut på
nytt på ekte priser. Alt stemte. Men ASKED rangerte nesten like godt når barene ble spilt
baklengs, 0,590 mot 0,595 over fire timer, og vanlig RSI på H1 ga 0,589. Den leser altså mest
siste trend. Tallene bygger på tre måneder og er usikre.

## Sammenligning av innganger, låst før trening

Brukeren valgte ekte chartbarer: M15 og H1 følger klokka, H4 og D1 begynner kl. 17 i New York.
Siste bar er den som er under dannelse. [Sammenligningen](../gx1/audit/window_comparison_v1.py)
gjelder 32, 64, 128 og 256 barer per tidsramme, med de rullende barene ved siden av.

- **Trening:** 2015–2023. **Dommer:** 2024–2025. Ingenting fra 2026 leses.
- **Modell:** CALM, to startpunkter, høyst 15 epoker, stopp etter tre uten bedring.
- **Valg:** lavest tap blant chartvinduene brukes i den endelige treningen på 2015–2025.

## Resultat av sammenligningen

141 842 rader i 2024–2025. Myntkast er 0,6931 i tap og 0,5 i evne.

| Inngang | Tap | Evne 1 t | Evne 4 t | 10 % sikreste, 4 t |
|---|---:|---:|---:|---:|
| 32 chartbarer | 0,69106 | 0,529 | 0,546 | 59,2 % |
| **64 chartbarer** | 0,69033 | 0,531 | 0,551 | 61,7 % |
| 128 chartbarer | 0,69045 | 0,531 | 0,551 | 61,3 % |
| 256 chartbarer | 0,69076 | 0,530 | 0,552 | 61,4 % |
| 64 rullende barer | 0,69035 | 0,534 | 0,554 | 60,2 % |
| Trærne, versjon 2 | 0,69070 | 0,539 | 0,550 | 60,5 % |
| Vanlig RSI på H1 | – | 0,524 | 0,540 | – |

64 chartbarer hadde lavest tap og brukes videre, etter regelen. Forskjellen til 128, 256, de
rullende barene og trærne er innenfor usikkerheten. Bare 32 barer var målbart dårligere. Med
barene baklengs ble evnen ikke lavere (0,558 mot 0,556 over fire timer, 3 547 rader). Modellen
bruker altså ikke rekkefølgen på barene. 2024–2025 stoppet også treningen, så tallene er litt for gode.

Alle tre utgavene trenes nå på 2015–2025 med 64 chartbarer, 30 epoker og stopp etter fem uten bedring.

## Endelig trening

Tap og evne over fire timer på januar–mars 2026, snitt av to startpunkter:

| Utgave | Tap | Evne 4 t | Best etter epoke |
|---|---:|---:|---|
| ASKED | 0,6823 | 0,594 | 2 og 1 |
| CALM | 0,6856 | 0,582 | 1 og 5 |
| LARGE | 0,6878 | 0,567 | 1 og 2 |

CALM, startpunkt 2, ble stoppet av strømvakten etter epoke 5 på én måling på 210,58 W (grense
210). Den ble kjørt på nytt fra start i `_002` med samme oppsett og ga de samme tallene.

## Testen

ASKED hadde lavest tap og ble testet. Snitt R er etter spread og finansiering.

| April–juni 2026 | Evne | Treff, alle | Treff, sikreste | Handler | Snitt R | Tilfeldig R |
|---|---:|---:|---|---:|---:|---:|
| Transformer, 4 t | 0,500 | 48,2 % | 90,2 % av 123 [60,9, 97,5] | 19 | 0,15 | 0,20 |
| Trærne, 4 t | 0,535 | 53,8 % | 76,1 % av 142 [56,7, 95,1] | 20 | -0,12 | -0,04 |
| Transformer, 1 t | 0,519 | 51,4 % | 65,6 % av 209 [32,5, 85,2] | 47 | 0,19 | -0,01 |
| Trærne, 1 t | 0,527 | 51,6 % | 58,8 % av 359 [45,1, 70,1] | 78 | 0,07 | 0,02 |

**Strøket:** evnen over fire timer var 0,4997, altså myntkast, og kravet var over 0,5. Handlene ga
mindre enn tilfeldige innganger. De sikreste varslene traff 90 %, men de 123 varslene er bare 15
adskilte hendelser på 17 dager, og 30 % kom på én dag. Første varsel i hver hendelse traff 73 %.
Det er for lite til å si noe sikkert, men stemmer med tidligere funn: modellen er best når den er
sikker. Egen opptelling med ny fasit og egen rangering ga samme tall.

Større nett hjalp ikke. Alle utgavene begynte å pugge etter få epoker.
