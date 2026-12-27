# Transformer på ti år, v1

27. desember 2026. Brukerens ordre: tren transformer på ti år med 30 epoker og tidlig stopp,
uten GC og lignende, 2015 til 2025, med validering og test i 2026.

**Status:** kravet er låst. Trening og test gjenstår.

## Oppsett, låst før trening

- **Data:** bare gullets egne M5-priser. Ingen GC, andre markeder eller makro.
- **Trening:** 2015–2025. **Validering:** januar–mars 2026. **Test:** april–juni 2026, lest én
  gang. Prisene fra 1. juli 2026 leses ikke.
- **Spørsmål:** hvilken side kommer først, 0,75 H1-ATR innen én time eller 1,5 innen fire.
  Fire timer avgjør, fordi bevegelsen er større mot spreaden.
- **To utgaver, to startpunkter hver:** ASKED er den tidligere transformeren. CALM lærer også
  markedet speilvendt, med mer demping og mindre steg. Lavest valideringstap testes.
- **Tidlig stopp:** når valideringstapet ikke er bedre på fem epoker. Beste epoke beholdes.
- **Målestokk:** trærne fra versjon 2, lært på de samme radene.
- **Bestått:** de 10 % sikreste over fire timer treffer over 50 % med 95 % intervall over uker, ikke
  dårligere enn trærne, og handlene gir pluss etter spread og finansiering og mer enn
  tilfeldige innganger. **Strøket:** ingen rangeringsevne eller tap. **Uklart:** ellers.

Den forrige transformeren var best etter tre av tolv epoker og pugget etterpå. April–juni er
bare tre måneder og er brukt til å måle andre modeller. Bestått åpner en prøve på senere
priser, ikke handel.
