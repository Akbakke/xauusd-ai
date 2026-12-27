# Transformer på ti år, v1

27. desember 2026. Brukerens ordre: tren transformer på ti år med 30 epoker og tidlig stopp,
uten GC og lignende, 2015 til 2025, med validering og test i 2026.

**Status:** 64 chartbarer er valgt. Endelig trening og test gjenstår. April–juni 2026 er ikke lest.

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
