# GX1 – status

Oppdatert 2. januar 2027. Denne siden erstatter `NEXT_RUN_POLICY.json`. Den sier hva som gjelder nå, og ikke mer.
Historikken står i [CURRENT_HANDOVER.md](CURRENT_HANDOVER.md) og i git.

## Låste regler

1. **Ingen pris- eller markedsdata fra og med 1. juli 2026 leses eller røres.** Nytt endelig hvelv for gull starter 1. januar 2027.
   Noen daglige filer ble hentet hele i oktober 2026. De kuttes på dato før verdiene brukes.
2. **Indikatorer slettes ikke.** Det modellen ikke bruker, kobles ut i feltlisten eller arkiveres i git.
3. **Bevegelse og kostnad måles i rullerende H1-ATR**, regnet bare av stolper som var lukket.
4. **Bare én dommer:** `gx1/judge/net_move.py`. Snittbevegelse etter spread og uten gulloppgangen, sikkert over 0 både for 2016–juni 2026
   og for 2022–juni 2026. Treffandelen er bare til orientering.
   **Unntak fra 31. desember 2026:** Nå leter vi etter retning uten kostnad og handel. Hvilken vei gull går minst 100 pips, dømmes av
   `gx1/judge/right_way.py`. Det godkjenner ingenting for handel.
   **Nytt vedtak samme dag:** Letingen etter retning i gullprisen alene er avsluttet. Statsnoten, nyhetskalenderen, klokken og nivåene er prøvd etter spread, i fire epoker.
5. Aldri M1 til retning. Ingen ordre, paper eller live. Rådata og vekter pushes aldri.
6. År vi har sett på før, er ikke bevis. Bare urørte priser er det.

## Hvor vi står

- Ingen modell er god nok til å handle på. Målingene er samlet i [docs/RUN_LOG.md](docs/RUN_LOG.md), en linje per kjøring.
- Etter den nye dommeren tjener ingen av modellene våre sikkert mer enn spreaden, heller ikke etter ny trening på rettede data: [docs/NET_MOVE_JUDGE_V1.md](docs/NET_MOVE_JUDGE_V1.md).
- **Nyest: Kan det vi ser idet gull bryter ut i en urolig time, skille utbrudd som går videre, fra dem som snur?** Kjørt én gang, uten handel og kostnad. **Nei, det er ikke vist.** Følger man alle utbrudd, går 21,8 / 23,5 / 22,0 % videre
  (2011–2021 / 2022–2024 / 2025–juni 2026), og rundt 60 % snur. De modellen velger, gir 25,9 / 27,7 / 29,0 %, men et myntkast med de samme stolpene gir 25,2 / 26,8 / 26,3 %. Statsnoten, sølv, kropp, volum, OFI, CVD og absorpsjon ga ikke noe som er vist.
  Ordreboken gjorde ikke modellen bedre. Det var bestilt som den siste prøven i gull-utforskningen: [docs/HOUR_BREAK_V1.md](docs/HOUR_BREAK_V1.md).
- **Prøven på gullpriser fra 2027 er låst, men ikke kjørt.** Modellen og formelen fra PHASE_1D_V2 er lært en siste gang og låst. De får **én** prøve på 78 uker, fra 8. mars 2027 til 1. september 2028. Svaret kan tidligst regnes ut
  9. september 2028, og da må du først si ja til at prisene hentes. Den gjelder når gull svinger mye, ikke hvilken vei. Mappen `PHASE_1D_2027_V1_MODELS` og begge mappene `PHASE_1D_2027_V1_DEV_20270102_004` skal ikke slettes:
  [docs/PHASE_1D_2027_V1.md](docs/PHASE_1D_2027_V1.md).
- **Kan en modell si når gull svinger mye og rent den neste timen, målt mot en rolig målestokk (snittet av H1-ATR de siste 20 dagene)?** Kjørt én gang, uten handel og kostnad. **Planen er bestått: Av timene modellen gir høyest sjanse (topp 10 %), blir flere rene enn med klokke og kalender, og gull svinger mer i dem, målt mot de siste 20 dagene. Men det sier mest at uro varer.**
  I topp 10 % ble 33,7 % rene i 2022–2024 og 32,0 % i 2025–juni 2026, mot 30,8 og 23,1 % med klokke og kalender. Det siste forspranget hviler mye på få urolige uker. Det er **ikke vist** at timene er renere enn et myntkast, eller at egne sjanser for slipp hjelper. Modellen er sikkert bedre enn en enkel formel med fem tall når alle timer regnes med, men i topp 10 % er formelen nesten like god (32,5 og 31,1 % rene).
  Det er de samme årene som før, så det er ikke et bevis. Bare priser fra 2027 kan vise om det holder. Modellen sier ikke hvilken vei, og den er ikke godkjent for handel: [docs/PHASE_1D_V2.md](docs/PHASE_1D_V2.md).
- **Kan en modell si når gull kommer til å gå langt og rent den neste timen, målt mot H1-ATR akkurat da?** Trær, HMM og nett er lært år for år framover og kjørt én gang, uten handel og kostnad. **Modellen varsler litt bedre enn klokken og kalenderen. Det var det eneste som
  måtte til for at Fase 1D er bestått.** Blant timene med høyest sjanse (topp 10 %) ble 32,8 % rene i 2022–2024 og 26,1 % i 2025–juni 2026, mot 31,6 og 24,2 % med klokke og kalender alene. Det er **ikke vist** at den kjenner igjen rene bevegelser, eller at gull går lenger i timene den velger enn i dem klokken velger. Den er ikke et filter mot whipsaw. Nesten hele løftet kommer fra uro i gull og VIX. HMM og andre
  markeder ga ikke noe som er vist, og nettet ga lite. Den sier ikke hvilken vei, og den er ikke godkjent for handel: [docs/PHASE_1D_V1.md](docs/PHASE_1D_V1.md).
- **Hvor mye beveger gull seg etter slipp, åpninger og brudd, og sier noe retningen på 1–5 dager?** Ren kartlegging, uten handel og kostnad. **Vi vet når gull beveger seg mest. Hvor mye, skifter fra år til år. Ingenting viser sikkert hvilken vei.**
  Klokkene i gull, kalender og statsnote går likt. KPI, jobbtall, Fed og aksjeåpningen gir store utslag i alle epoker, men det er ikke vist at formen er noe annet enn et myntkast. Brudd av gårsdagen og de siste 12 timene viser ingen sikker vei, og det
  er ikke vist at stop-hunt er vanligere enn det motsatte. Renter, VIX, andre markeder og gulls egen trend: 0 av 99 ruter er stabile. Prøven er grov: et ekte tegn på 3–5 poeng ville oftest ikke blitt sett:
  [docs/PHASE_1C_V1.md](docs/PHASE_1C_V1.md).
- **Kan en utløser skille ekte ekspansjon fra støy, slik at trenden sier retningen?** **Nei.** 17 utløsere (brudd av Asia, gårsdagen, siste timer, verdiområde, luftlommer og nyhetsrekkevidde) er prøvd med trenden og de tre filtrene fra
  steg 1, uten handel og kostnad. På alle signalene er retningen riktig i 46–52 %, ikke bedre enn flaks og ikke bedre enn trenden alene. 0 av 498 ruter er stabile. Brudd av gårsdagen og av de siste 12 timene gir litt flere store bevegelser, men nesten
  like ofte feil vei: [docs/EXPANSION_V1.md](docs/EXPANSION_V1.md).
- **Når kommer de store bevegelsene i gull, og hva avslører retningen?** Tre studier med ren statistikk, uten handel og kostnad, er kjørt én gang hver.
  - Pris: De kommer oftest 07–11 i New York, rundt nyheter og når gull alt er i bevegelse, ikke ut av lav volatilitet. Når det blir stort, går gull oftest med trenden, i alle fire epoker. Men på alle starter er de
    samme tegnene riktige i 46–50 %, så de sier **ikke** retningen på forhånd: [docs/BIG_MOVES_V1.md](docs/BIG_MOVES_V1.md).
  - Ordreboken: Ingen tegn er stabile, og boken legger ikke til noe utover prisen: [docs/BIG_MOVES_BOOK_V1.md](docs/BIG_MOVES_BOOK_V1.md).
  - Andre markeder, faste klokkeslett og nyheter: De sier når, ikke hvilken vei. 4 av 5 726 forsøk er stabile, og alle er svake: [docs/BIG_MOVES_DRIVERS_V1.md](docs/BIG_MOVES_DRIVERS_V1.md).
- **Leder statsnoten gull, og finnes det en enkel regel som tjener i alle fire epoker?** Begge studiene er kjørt én gang, etter spread og uten gulloppgangen.
  - Rykk i noten: 0 av 24 forsøk består. Etter 15-minutters rykk går gull i snitt samme vei de neste to timene, +0,059 H1-ATR [+0,018, +0,100], men spreaden koster 0,090:
    [docs/US10Y_LEAD_V1.md](docs/US10Y_LEAD_V1.md).
  - Regel-skanneren: **Ingen regel er vist å tjene.** 1 av 22 110 forsøk er et svakt spor, og ingen kom over den strenge grensen. Dommeren `net_move.py` sier også ja til den regelen, men det
    teller ikke, for den er valgt på de samme årene. Uten den beste handelen er den ikke godkjent. Vårt beste anslag er at den egentlig taper litt: [docs/RULE_MINER_V1.md](docs/RULE_MINER_V1.md).
- **Fortsetter de største døgnbevegelsene?** Regelen holdt ikke kravet. Den kommer fra 100-pips-prøven og er prøvd én gang på andre priser. Ti andre markeder ga
  +1,05 poeng bedre enn flaks [+0,03, +2,09]. Det er under grensen på +2 i planen, så ingenting bygges på regelen. Gull fra juli 2006 til 2015 ga +3,4 [−0,1, +6,9], og det er ikke
  sikkert. Regnet ut etterpå: Den som handler straks varselet dukker opp, er ikke vist å gjøre det bedre enn flaks:
  [docs/LARGE_DAYS_V1.md](docs/LARGE_DAYS_V1.md).
- **Hvilken vei går gull minst 100 pips?** Tolv modeller fra fire fagfelt er tunet hver for seg, samkjørt og målt én gang. De 10 % sikreste
  varslene fikk rett i 53,4 % av tilfellene fra 2022, 3,4 poeng bedre enn flaks [+0,2, +6,4]. Kravet er bestått, men så vidt. 96 % av varslene peker samme vei
  som gull gikk det siste døgnet, og modellen er ikke vist å kunne mer om retningen enn det. Det meste kommer fra 2025 og 2026, og 2016–2021 støtter det ikke. Et spor på
  brukte år, ikke et bevis:
  [docs/HUNDRED_PIPS_V1.md](docs/HUNDRED_PIPS_V1.md).
- De fire fagfelt-modellene (struktur, prisform, trend, regime og makro) er trent og målt én gang, med fire timers horisont, og ingen besto.
  De 10 % sikreste varslene fra snittet av de fire gir −0,050 H1-ATR etter spread og uten gulloppgangen for hele perioden, og −0,032 fra 2022.
  De legges bort og justeres ikke på de samme årene: [docs/FOUR_EXPERTS_V1.md](docs/FOUR_EXPERTS_V1.md).
- Feltmodulene og treneren beholdes: [docs/FEATURE_MODULES_V1.md](docs/FEATURE_MODULES_V1.md).
- **Sidestudie, valuta: gir de kjente fiksene en retning?** Kjørt én gang, uten handel og kostnad. USDJPY faller etter Tokyo-fiksen kl. 09:55 på gotobi-dager: 62,6 % av dagene fra 2022 [57,1, 67,7], 4,5 pips i snitt, mot 51,8 % på vanlige dager.
  Det meste kommer på fem minutter. Det var slik også i 2015–2021. I første halvår 2026 var fallet hentet inn igjen til 10:30. EURUSD snur etter London-fiksen kl. 16:00, men bare 0,7 pips, under spreaden. Månedsslutt har for få dager. [docs/FX_FIXES_V1.md](docs/FX_FIXES_V1.md).
  **Den samme gotobi-regelen holdt uendret på januar 2005–september 2015:** 63,8 % av 770 dager [60,4, 67,2] mot 55,8 % på vanlige dager, men bare 2,6 pips i snitt. De fem første minuttene alene tåler ikke etterprøvingen. Kostnad er ikke regnet inn, og ingen handel er godkjent: [docs/GOTOBI_OLD_V1.md](docs/GOTOBI_OLD_V1.md).
- Neste steg er ikke bestemt. Utløserne, signalene fra statsnoten og reglene i skanneren justeres ikke på de samme årene. Oppskriften for den samkjørte modellen og regelen for store døgnbevegelser er låst og justeres ikke. Etter planen skal regelen
  for store døgnbevegelser følges uendret på nye priser, uten at noe bygges på den. Skal en modell eller regel følges på priser fra 2027, må måten låses før første varsel leses.
- Ingen trening pågår, og ingen gammel engangsplan kan kjøres på nytt.

## Koden

- Koden som er i bruk, står i [SYSTEM_MAP.md](SYSTEM_MAP.md).
- Døde studier og trenere ble arkivert 30. desember 2026. Alt finnes i git-taggen `archive/full-codebase-before-cleanup-20261230`.
  Én fil hentes tilbake med `git checkout archive/full-codebase-before-cleanup-20261230 -- STI`.
- Eldre dokumenter og noen låste engangsruter nevner fortsatt `NEXT_RUN_POLICY.json`. For status betyr det denne siden. De gamle
  bindingene står i samme fil i taggen. Uten filen er engangsrutene stengt, og det skal de være.

## Data

- Filer i `GX1_DATA` og `GX1_RUNS` slettes bare med `gx1.scripts.cleanup_gx1_evidence_v1`. Verktøyet nekter å slette det
  [docs/PROTECTED_PATHS.md](docs/PROTECTED_PATHS.md) og de andre styrende dokumentene nevner.
- `/home/andre2/src/GX1_ENGINE` slettes aldri. Der ligger git-lageret til dette prosjektet.

## Originalbestillingen

[docs/ORIGINAL_PROJECT_GOAL.md](docs/ORIGINAL_PROJECT_GOAL.md) står uendret. `scripts/gx1_handover.sh` kontrollerer den mot
SHA-256 `4f6014796974d854d37d166a20afe49ccee2c6d3d0cb652e5b0f0a44a6c4bcc3`.
