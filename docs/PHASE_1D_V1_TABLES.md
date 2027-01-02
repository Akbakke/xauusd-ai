# PHASE_1D_V1: alle tabellene

Laget av filene fra kjøringen `PHASE_1D_V1_20270101_001`. Planen, svarene og det tallene betyr, står i [PHASE_1D_V1.md](PHASE_1D_V1.md).

- Tre tall med skråstrek mellom er alltid 2011–2021 / 2022–2024 / 2025–juni 2026.
- Pluss er alltid bedre for den som står først, også for Brier. **Uthevet** betyr at forskjellen er sikker både med enkeltuker og med åtte uker på rad. Hakeparenteser er 95 %-intervaller med enkeltuker.
- `TABLE` er en enkel telling av hvor ofte det ble rent før. `CLOCK` er klokke og kalender. `MEMORY` vet også hvor ofte det ble rent på samme klokkeslett de siste 60 dagene. `HMM` og `VOL` er klokke og kalender med HMM eller med uro i gull og VIX. `NO_HMM` og `NO_CROSS` er alt uten HMM
  eller uten andre markeder. `FULL` er hovedmodellen, som ser alt. `TCN` er nettet, og `BLEND` er snittet av `FULL` og `TCN`.
- Topp 10 % er timene modellen ga høyest sjanse i epoken.

## Hvor godt modellene traff

Tabellen viser hvor godt hver modell skilte rene timer fra de andre, målt på 124 129 / 33 904 / 16 862 vinduer på 60 minutter. Det begynner et nytt hver hele og halve time, så de ligger delvis oppå hverandre. Her kalles de timer.

| Modell | AUC | Brier | Brier, % bedre enn `CLOCK` |
|---|---:|---:|---:|
| `TABLE` | 0,746 / 0,770 / 0,683 | 0,0739 / 0,0686 / 0,0688 | +0,5 / −0,6 / −0,9 |
| `CLOCK` | 0,751 / 0,783 / 0,711 | 0,0743 / 0,0682 / 0,0682 |  |
| `MEMORY` | 0,753 / 0,786 / 0,722 | 0,0743 / 0,0680 / 0,0676 | +0,0 / +0,3 / +0,8 |
| `HMM` | 0,755 / 0,787 / 0,716 | 0,0741 / 0,0680 / 0,0682 | +0,3 / +0,2 / −0,0 |
| `VOL` | 0,771 / 0,801 / 0,756 | 0,0729 / 0,0673 / 0,0664 | +1,9 / +1,3 / +2,6 |
| `NO_HMM` | 0,773 / 0,803 / 0,759 | 0,0728 / 0,0671 / 0,0662 | +2,0 / +1,6 / +2,9 |
| `NO_CROSS` | 0,771 / 0,801 / 0,756 | 0,0728 / 0,0673 / 0,0664 | +1,9 / +1,3 / +2,7 |
| `FULL` | 0,773 / 0,803 / 0,757 | 0,0728 / 0,0672 / 0,0663 | +2,0 / +1,5 / +2,8 |
| `TCN` | 0,774 / 0,805 / 0,765 | 0,0723 / 0,0670 / 0,0661 | +2,6 / +1,8 / +3,1 |
| `BLEND` | 0,775 / 0,806 / 0,764 | 0,0723 / 0,0669 / 0,0661 | +2,6 / +1,8 / +3,1 |

Tabellen under viser hvor mange prosent som ble rene av timene med høyest sjanse.

| Rene, % | Topp 10 % | Topp 20 % | Topp 10 % med grensen fra året før | Andel av timene som kom over grensen, % |
|---|---:|---:|---:|---:|
| *Alle timer* | 8,7 / 8,3 / 7,8 | 8,7 / 8,3 / 7,8 |  |  |
| `TABLE` | 27,0 / 30,9 / 23,9 | 22,5 / 23,6 / 17,3 | 27,4 / 30,8 / 26,0 | 8,0 / 10,2 / 6,1 |
| `CLOCK` | 27,7 / 31,6 / 24,2 | 22,6 / 24,3 / 18,1 | 27,2 / 31,1 / 24,6 | 8,8 / 10,7 / 9,3 |
| `MEMORY` | 28,0 / 31,7 / 24,4 | 22,6 / 24,5 / 18,7 | 27,5 / 31,6 / 24,6 | 9,0 / 10,3 / 9,2 |
| `HMM` | 28,2 / 31,2 / 24,0 | 22,6 / 24,2 / 18,5 | 27,8 / 30,9 / 24,5 | 9,1 / 10,7 / 9,3 |
| `VOL` | 29,3 / 32,7 / 25,5 | 23,4 / 24,6 / 20,1 | 29,5 / 32,9 / 26,2 | 9,9 / 9,7 / 7,6 |
| `NO_HMM` | 29,6 / 33,2 / 26,1 | 23,5 / 24,8 / 20,0 | 29,4 / 33,3 / 27,6 | 9,9 / 9,5 / 7,7 |
| `NO_CROSS` | 29,3 / 32,8 / 26,3 | 23,4 / 24,7 / 20,1 | 29,3 / 32,8 / 26,8 | 9,9 / 9,7 / 7,5 |
| `FULL` | 29,4 / 32,8 / 26,1 | 23,5 / 24,7 / 19,8 | 29,4 / 33,0 / 27,7 | 9,8 / 9,6 / 7,7 |
| `TCN` | 29,4 / 33,0 / 25,5 | 23,7 / 25,1 / 20,0 | 29,5 / 33,3 / 27,9 | 9,6 / 9,7 / 7,3 |
| `BLEND` | 29,8 / 33,3 / 25,9 | 23,7 / 25,0 / 20,1 | 29,7 / 33,3 / 28,2 | 9,8 / 9,6 / 7,4 |

- 0,50 i AUC er ren gjetning. Lavere Brier er bedre.
- Hvem som er i topp 10 %, vet vi først når epoken er over. Grensen fra året før var kjent på forhånd. Med den varsler modellene ulikt mange timer, og en modell som varsler færre, får lettere høy andel rene. Kolonnen egner seg derfor ikke til å kåre den beste.

## Hva hver del gir

Tabellen viser hvor mye høyere AUC den første modellen har enn den andre.

| Forskjell i AUC | 2011–2021 | Uten 2011 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|---:|
| `FULL` mot `CLOCK` | **+0,021** [+0,018, +0,025] | +0,021 [+0,018, +0,025] | **+0,020** [+0,014, +0,026] | **+0,046** [+0,033, +0,058] |
| `FULL` mot `TABLE` | **+0,027** [+0,023, +0,030] | +0,028 [+0,025, +0,032] | **+0,033** [+0,025, +0,040] | **+0,074** [+0,059, +0,091] |
| `HMM` mot `CLOCK` | **+0,0035** [+0,0021, +0,0049] | +0,0036 [+0,0021, +0,0052] | **+0,0042** [+0,0013, +0,0075] | +0,0041 [−0,0013, +0,0098] |
| `HMM` mot `TABLE` | **+0,0089** [+0,0065, +0,0114] | +0,011 [+0,008, +0,013] | **+0,017** [+0,012, +0,023] | **+0,033** [+0,023, +0,043] |
| `VOL` mot `CLOCK` | **+0,020** [+0,017, +0,023] | +0,020 [+0,016, +0,023] | **+0,018** [+0,013, +0,024] | **+0,045** [+0,033, +0,057] |
| `VOL` mot `TABLE` | **+0,025** [+0,022, +0,029] | +0,027 [+0,023, +0,031] | **+0,031** [+0,024, +0,038] | **+0,073** [+0,058, +0,090] |
| `FULL` mot `NO_HMM` | −0,0000 [−0,0005, +0,0004] | −0,0000 [−0,0005, +0,0005] | −0,0005 [−0,0012, +0,0002] | −0,0015 [−0,0036, +0,0004] |
| `FULL` mot `NO_CROSS` | **+0,0013** [+0,0005, +0,0023] | +0,0015 [+0,0007, +0,0024] | +0,0017 [−0,0003, +0,0036] | +0,0010 [−0,0036, +0,0055] |
| `BLEND` mot `FULL` | **+0,0024** [+0,0015, +0,0032] | +0,0026 [+0,0017, +0,0034] | **+0,0030** [+0,0017, +0,0044] | **+0,0067** [+0,0038, +0,0098] |
| `MEMORY` mot `CLOCK` | **+0,0020** [+0,0012, +0,0028] | +0,0025 [+0,0016, +0,0033] | **+0,0036** [+0,0017, +0,0054] | **+0,011** [+0,006, +0,015] |
| `FULL` mot `MEMORY` | **+0,019** [+0,016, +0,022] | +0,019 [+0,016, +0,022] | **+0,016** [+0,011, +0,022] | **+0,035** [+0,024, +0,046] |
| `TCN` mot `CLOCK` | **+0,022** [+0,019, +0,026] | +0,023 [+0,019, +0,027] | **+0,022** [+0,016, +0,029] | **+0,053** [+0,039, +0,067] |
| `TCN` mot `FULL` | +0,0013 [−0,0003, +0,0028] | +0,0017 [+0,0002, +0,0031] | **+0,0026** [+0,0003, +0,0051] | **+0,0077** [+0,0025, +0,0132] |

Tabellen under viser det samme for Brier.

| Forskjell i Brier | 2011–2021 | Uten 2011 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|---:|
| `FULL` mot `CLOCK` | **+0,0015** [+0,0012, +0,0018] | +0,0012 [+0,0009, +0,0014] | **+0,0010** [+0,0007, +0,0014] | **+0,0019** [+0,0012, +0,0025] |
| `FULL` mot `TABLE` | **+0,0011** [+0,0009, +0,0014] | +0,0014 [+0,0011, +0,0016] | **+0,0014** [+0,0010, +0,0019] | **+0,0025** [+0,0017, +0,0032] |
| `HMM` mot `CLOCK` | +0,0002 [+0,0000, +0,0004] | +0,0002 [+0,0000, +0,0003] | +0,0002 [−0,0000, +0,0003] | −0,0000 [−0,0004, +0,0003] |
| `HMM` mot `TABLE` | −0,0002 [−0,0005, +0,0001] | +0,0004 [+0,0002, +0,0006] | **+0,0006** [+0,0002, +0,0009] | +0,0006 [+0,0000, +0,0011] |
| `VOL` mot `CLOCK` | **+0,0014** [+0,0011, +0,0017] | +0,0011 [+0,0009, +0,0013] | **+0,0009** [+0,0006, +0,0012] | **+0,0018** [+0,0011, +0,0024] |
| `VOL` mot `TABLE` | **+0,0010** [+0,0007, +0,0013] | +0,0013 [+0,0011, +0,0015] | **+0,0013** [+0,0009, +0,0017] | **+0,0024** [+0,0016, +0,0031] |
| `FULL` mot `NO_HMM` | +0,0000 [−0,0000, +0,0001] | +0,0000 [−0,0000, +0,0001] | −0,0001 [−0,0001, +0,0000] | −0,0001 [−0,0002, +0,0000] |
| `FULL` mot `NO_CROSS` | **+0,0001** [+0,0000, +0,0001] | +0,0001 [+0,0000, +0,0001] | +0,0001 [−0,0000, +0,0003] | +0,0001 [−0,0002, +0,0003] |
| `BLEND` mot `FULL` | **+0,0004** [+0,0003, +0,0006] | +0,0002 [+0,0001, +0,0002] | **+0,0002** [+0,0001, +0,0004] | **+0,0002** [+0,0000, +0,0004] |

Tabellen under viser hvor mange prosent som ble rene blant de øverste hos den første mot den andre, og om forskjellen i topp 10 % er sikker.

| Rene, % | Topp 10 %, 2022–2024 | Topp 10 %, 2025–juni 2026 | Topp 20 %, 2022–2024 | Topp 20 %, 2025–juni 2026 | Sikker i topp 10 %? |
|---|---:|---:|---:|---:|---:|
| `FULL` mot `CLOCK` | 32,8 mot 31,6 | 26,1 mot 24,2 | 24,7 mot 24,3 | 19,8 mot 18,1 | **ja** |
| `FULL` mot `TABLE` | 32,8 mot 30,9 | 26,1 mot 23,9 | 24,7 mot 23,6 | 19,8 mot 17,3 | **ja** |
| `HMM` mot `CLOCK` | 31,2 mot 31,6 | 24,0 mot 24,2 | 24,2 mot 24,3 | 18,5 mot 18,1 | nei |
| `HMM` mot `TABLE` | 31,2 mot 30,9 | 24,0 mot 23,9 | 24,2 mot 23,6 | 18,5 mot 17,3 | nei |
| `VOL` mot `CLOCK` | 32,7 mot 31,6 | 25,5 mot 24,2 | 24,6 mot 24,3 | 20,1 mot 18,1 | nei |
| `VOL` mot `TABLE` | 32,7 mot 30,9 | 25,5 mot 23,9 | 24,6 mot 23,6 | 20,1 mot 17,3 | **ja** |
| `FULL` mot `NO_HMM` | 32,8 mot 33,2 | 26,1 mot 26,1 | 24,7 mot 24,8 | 19,8 mot 20,0 | nei |
| `FULL` mot `NO_CROSS` | 32,8 mot 32,8 | 26,1 mot 26,3 | 24,7 mot 24,7 | 19,8 mot 20,1 | nei |
| `BLEND` mot `FULL` | 33,3 mot 32,8 | 25,9 mot 26,1 | 25,0 mot 24,7 | 20,1 mot 19,8 | nei |

- Sjansene for 2011 er dårlige hos alle modellene som lærer, slik planen sa på forhånd. Rekkefølgen av timene er like god som i andre år. Kolonnen uten 2011 er bare regnet med enkeltuker og er aldri uthevet.
- De 4 siste radene i den første tabellen er vist ved siden av, og ingen krav hviler på dem. `MEMORY` vet også hvor ofte det ble rent på samme klokkeslett de siste 60 dagene.

## Gikk gull faktisk lenger?

Tabellen viser hvor langt gull gikk i snitt i topp 10 % hos hver modell, målt på tre måter, og hvor høy H1-ATR var.

| Topp 10 % hos | Prosent av prisen | H1-ATR | Rolig målestokk | H1-ATR mot snittet av 20 dager |
|---|---:|---:|---:|---:|
| *Alle timer* | 0,26 / 0,25 / 0,41 | 1,04 / 1,04 / 1,02 | 1,03 / 1,03 / 1,06 | 1,01 / 1,01 / 1,05 |
| `CLOCK` | 0,49 / 0,49 / 0,61 | 1,96 / 2,15 / 1,67 | 1,87 / 2,06 / 1,67 | 0,99 / 0,99 / 1,02 |
| `TABLE` | 0,49 / 0,50 / 0,60 | 1,95 / 2,12 / 1,67 | 1,87 / 2,05 / 1,69 | 0,99 / 0,99 / 1,03 |
| `FULL` | 0,46 / 0,49 / 0,62 | 2,03 / 2,19 / 1,75 | 1,84 / 2,06 / 1,72 | 0,92 / 0,96 / 0,98 |
| `TCN` | 0,46 / 0,49 / 0,60 | 2,06 / 2,22 / 1,78 | 1,87 / 2,09 / 1,72 | 0,92 / 0,96 / 0,96 |
| `BLEND` | 0,46 / 0,49 / 0,61 | 2,05 / 2,20 / 1,78 | 1,86 / 2,07 / 1,74 | 0,92 / 0,96 / 0,97 |

Tabellen under viser hvor mye lenger gull gikk hos `FULL` enn hos `CLOCK`, og hvor mange flere som ble rene på den rolige målestokken.

| `FULL` minus `CLOCK` | 2011–2021 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|
| Topp 10 %, prosent av prisen | −0,030 [−0,038, −0,023] | −0,006 [−0,015, +0,002] | +0,003 [−0,022, +0,029] |
| Topp 10 %, rolig målestokk | −0,04 [−0,06, −0,01] | +0,00 [−0,03, +0,03] | +0,05 [−0,01, +0,13] |
| Topp 20 %, prosent av prisen | −0,011 [−0,016, −0,005] | +0,001 [−0,004, +0,006] | +0,020 [+0,003, +0,041] |
| Topp 20 %, rolig målestokk | −0,01 [−0,03, +0,00] | +0,00 [−0,02, +0,02] | +0,03 [−0,02, +0,10] |
| Rene på den rolige målestokken, topp 10 %, poeng | −0,8 [−1,4, −0,2] | +0,3 [−0,6, +1,3] | −0,4 [−2,3, +1,2] |
| Rene på den rolige målestokken, topp 20 %, poeng | −0,5 [−0,8, −0,1] | −0,3 [−0,9, +0,3] | +0,1 [−0,9, +1,2] |

Tabellen under viser AUC når en ren time måles på den rolige målestokken i stedet for H1-ATR.

| AUC, rolig målestokk | 2011–2021 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|
| `CLOCK` | 0,725 [0,713, 0,736] | 0,763 [0,746, 0,780] | 0,672 [0,645, 0,699] |
| `TABLE` | 0,726 [0,714, 0,737] | 0,755 [0,739, 0,772] | 0,651 [0,625, 0,678] |
| `FULL` | 0,730 [0,718, 0,742] | 0,771 [0,756, 0,787] | 0,692 [0,669, 0,717] |
| `FULL` minus `CLOCK` | +0,0059 [+0,0014, +0,0104] | +0,0086 [+0,0007, +0,0173] | +0,020 [+0,003, +0,037] |

- **Et ja på nr. 1 kan komme av at H1-ATR er lav. Vi sier at gull faktisk går lenger bare når topp 10 % hos `FULL` går lenger enn topp 10 % hos `CLOCK` på den rolige målestokken, med hele intervallet over 0 i begge de nye epokene.** Kravet er ikke nådd.
- Den rolige målestokken er snittet av H1-ATR de siste 20 dagene. Er siste kolonne i den første tabellen under 1, var H1-ATR lavere enn det da timen begynte. Tabellene her er bare regnet med enkeltuker, og ingen dom hviler på dem.

## Hva de øverste ble

Tabellen viser hvor mange prosent av timene som ble rene, store begge veier, sving eller rolige, og hvor mange av de store som var whipsaw.

| Prosent av timene | Rene | Store begge veier | Sving | Rolige | Whipsaw blant de store |
|---|---:|---:|---:|---:|---:|
| *Alle timer* | 8,7 / 8,3 / 7,8 | 1,6 / 1,9 / 1,0 | 5,3 / 5,1 / 5,2 | 84,4 / 84,7 / 86,0 | 15,7 / 18,5 / 11,6 |
| `CLOCK` topp 10 % | 27,7 / 31,6 / 24,2 | 9,6 / 13,8 / 5,2 | 18,7 / 19,5 / 18,2 | 44,0 / 35,1 / 52,4 | 25,7 / 30,4 / 17,6 |
| `FULL` topp 10 % | 29,4 / 32,8 / 26,1 | 10,6 / 14,2 / 6,0 | 19,4 / 20,6 / 18,9 | 40,6 / 32,4 / 49,0 | 26,5 / 30,3 / 18,7 |
| `TCN` topp 10 % | 29,4 / 33,0 / 25,5 | 11,3 / 14,7 / 6,9 | 19,4 / 20,8 / 18,6 | 39,9 / 31,4 / 49,0 | 27,7 / 30,9 / 21,4 |
| `BLEND` topp 10 % | 29,8 / 33,3 / 25,9 | 11,0 / 14,2 / 6,7 | 19,7 / 21,0 / 19,1 | 39,5 / 31,4 / 48,4 | 27,0 / 29,9 / 20,5 |
| `CLOCK` topp 20 % | 22,6 / 24,3 / 18,1 | 6,3 / 8,4 / 3,4 | 15,3 / 15,7 / 13,7 | 55,7 / 51,6 / 64,8 | 21,9 / 25,7 / 16,0 |
| `FULL` topp 20 % | 23,5 / 24,7 / 19,8 | 6,7 / 8,4 / 4,0 | 15,8 / 16,3 / 14,7 | 54,0 / 50,6 / 61,5 | 22,1 / 25,4 / 16,8 |

Tabellen under viser om de rene fikk høyere sjanse enn de som gikk begge veier, blant timene som gikk minst 1,5 én vei.

| AUC blant de store | 2011–2021 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|
| `CLOCK` | 0,33 [0,31, 0,34] | 0,27 [0,25, 0,29] | 0,37 [0,31, 0,42] |
| `FULL` | 0,30 [0,29, 0,31] | 0,27 [0,25, 0,29] | 0,31 [0,26, 0,36] |
| `TCN` | 0,27 [0,26, 0,28] | 0,25 [0,22, 0,27] | 0,27 [0,23, 0,33] |
| `BLEND` | 0,28 [0,27, 0,30] | 0,26 [0,24, 0,28] | 0,29 [0,24, 0,34] |

- Stor er minst 1,5 H1-ATR én vei. Begge veier er 0,5 eller mer også den andre veien. Sving er 0,5 eller mer begge veier uten å nå 1,5.
- Tallet sier hvor ofte en ren time fikk høyere sjanse enn en som gikk langt begge veier. Under 0,50 er modellen **ikke** et filter mot whipsaw. `FULL` er sikkert under 0,50 i begge de nye epokene. Høy sjanse betyr altså oftere stor, men også oftere begge veier.

## Mot mynten

Tabellen viser hvor mange av topp 10 % hos `FULL` som ble rene, mot hvor mange mynten gir i de samme timene med like store stolper.

| `FULL`, topp 10 % | 2011–2021 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|
| Ble rene, % | 29,4 | 32,8 | 26,1 |
| Rene med mynten, % | 29,8 | 31,8 | 24,3 |
| Forsprang på mynten, poeng | −0,4 [−1,1, +0,3] | +1,0 [−0,4, +2,5] | +1,8 [−0,2, +4,0] |
| Samme tall, med åtte uker på rad | [−1,1, +0,2] | [−0,4, +2,6] | [+0,0, +3,7] |
| Forsprang på mynten, minus det alle timer har, poeng | **−1,0** [−1,7, −0,3] | +0,3 [−1,0, +1,7] | +0,8 [−1,1, +2,6] |
| Samme tall, med åtte uker på rad | [−1,6, −0,4] | [−1,0, +1,8] | [−0,9, +2,4] |
| Alle timer: forsprang på mynten, poeng | **+0,6** [+0,4, +0,7] | **+0,7** [+0,4, +0,9] | **+1,1** [+0,7, +1,5] |

- Et ja på nr. 8 krever at både forsprang på mynten og det som er utover alle timer, er sikkert over 0 i begge de nye epokene.
- **Med grensen fra året før**, som var kjent på forhånd, er forspranget på mynten −0,3 [−1,1, +0,4] / +1,0 [−0,5, +2,5] / +1,8 [−0,6, +4,2] poeng, og utover det alle timer har −0,9 [−1,6, −0,2] / +0,3 [−1,0, +1,7] / +0,7 [−1,4, +2,9] poeng.

## Kan prosentene tas på ordet?

Tabellen viser hva `FULL` lovet og hvor mange prosent som ble rene, i ti like store grupper fra lavest til høyest sjanse.

| Gruppe | 2011–2021, lovet | 2011–2021, ble | 2022–2024, lovet | 2022–2024, ble | 2025–juni 2026, lovet | 2025–juni 2026, ble |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0,7 | 1,0 | 0,5 | 0,5 | 0,8 | 1,1 |
| 2 | 1,3 | 1,4 | 1,0 | 1,0 | 1,7 | 1,4 |
| 3 | 2,1 | 2,5 | 1,7 | 2,1 | 2,5 | 2,3 |
| 4 | 3,2 | 3,9 | 2,6 | 3,1 | 3,4 | 3,8 |
| 5 | 4,5 | 5,1 | 3,6 | 4,3 | 4,3 | 4,6 |
| 6 | 6,0 | 6,6 | 4,7 | 5,5 | 5,4 | 6,4 |
| 7 | 7,9 | 8,9 | 6,2 | 6,8 | 6,9 | 8,2 |
| 8 | 10,9 | 11,1 | 8,9 | 10,6 | 9,1 | 10,2 |
| 9 | 17,4 | 17,6 | 15,9 | 16,5 | 13,7 | 13,5 |
| 10 | 32,1 | 29,4 | 31,4 | 32,8 | 26,0 | 26,1 |

Tabellen under viser helningen og snittet for hele epoken.

| `FULL` | 2011–2021 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|
| Helning | 0,88 [0,85, 0,91] | 0,96 [0,92, 1,01] | 0,95 [0,89, 1,01] |
| Samme tall, med åtte uker på rad | [0,83, 0,94] | [0,92, 1,01] | [0,88, 1,02] |
| Lovet i snitt, % | 8,6 | 7,6 | 7,4 |
| Ble rene, % | 8,7 | 8,3 | 7,8 |
| Lovet for mye (+) eller for lite (−), % | −1 | −8 | −5 |
| Innenfor kravet | ja | ja | ja |

Tabellen under viser `FULL` hvert år for seg, uten intervall.

| År | Lovet, % | Ble rene, % | Helning | AUC |
|---|---:|---:|---:|---:|
| 2011 | 10,2 | 9,8 | 0,56 | 0,768 |
| 2012 | 10,0 | 9,6 | 0,86 | 0,792 |
| 2013 | 8,4 | 9,8 | 0,85 | 0,755 |
| 2014 | 9,0 | 9,6 | 0,91 | 0,743 |
| 2015 | 9,2 | 9,2 | 1,10 | 0,783 |
| 2016 | 8,6 | 8,3 | 0,95 | 0,755 |
| 2017 | 8,0 | 8,0 | 0,99 | 0,764 |
| 2018 | 7,6 | 7,5 | 1,04 | 0,776 |
| 2019 | 7,8 | 8,7 | 1,02 | 0,790 |
| 2020 | 7,9 | 7,8 | 0,95 | 0,768 |
| 2021 | 7,9 | 7,8 | 1,04 | 0,818 |
| 2022 | 7,6 | 8,0 | 0,93 | 0,795 |
| 2023 | 7,7 | 8,3 | 1,05 | 0,823 |
| 2024 | 7,6 | 8,7 | 0,91 | 0,789 |
| 2025 | 7,4 | 7,8 | 0,94 | 0,761 |
| 2026 | 7,3 | 7,7 | 0,98 | 0,748 |

- Kravet er en helning fra 0,8 til 1,25 og sjanser som i snitt er høyst 20 % for høye eller for lave, i begge de nye epokene. Under 1 er modellen for skråsikker, over 1 for forsiktig.
- `FULL` hadde høyere AUC enn `CLOCK` i alle de 12 årene fra 2015, og også i 2011–2014. De fire første ble brukt da innstillingene ble valgt, så de kan være litt for gode. Ingen krav hviler på denne tabellen.

## Klokkeslett og slipp

Tabellen viser hvor mange timer som ble rene på hvert sted, og hvor godt `CLOCK` og `FULL` traff der.

| Starter | Antall | Rene, % | AUC `CLOCK` | AUC `FULL` | Topp 10 % `CLOCK` | Topp 10 % `FULL` |
|---|---:|---:|---:|---:|---:|---:|
| Alle 60-minutters starter | 124 129 / 33 904 / 16 862 | 8,7 / 8,3 / 7,8 | 0,75 / 0,78 / 0,71 | 0,77 / 0,80 / 0,76 | 27,7 / 31,6 / 24,2 | 29,4 / 32,8 / 26,1 |
| Slipp | 676 / 195 / 92 | 38,9 / 42,1 / 33,7 | 0,48 / 0,51 / 0,59 | 0,54 / 0,52 / 0,59 | 31,1 / 48,7 / 76,1 | 46,7 / 38,5 / 65,2 |
| Fem minutter etter slipp | 676 / 195 / 92 | 32,4 / 31,8 / 26,1 | 0,47 / 0,52 / 0,59 | 0,57 / 0,53 / 0,58 | 26,6 / 26,9 / 13,0 | 37,0 / 23,1 / 34,8 |
| 03:00, London-åpningen | 2835 / 773 / 384 | 13,4 / 10,0 / 5,2 | 0,54 / 0,64 / 0,59 | 0,60 / 0,60 / 0,58 | 14,8 / 25,4 / 7,8 | 19,4 / 16,8 / 10,4 |
| 08:30 uten slipp | 2231 / 601 / 305 | 24,4 / 28,6 / 17,4 | 0,53 / 0,54 / 0,57 | 0,61 / 0,62 / 0,64 | 26,0 / 42,5 / 26,2 | 30,0 / 39,9 / 16,4 |
| 09:30, aksjer | 2837 / 774 / 385 | 29,6 / 34,9 / 29,4 | 0,55 / 0,53 / 0,51 | 0,58 / 0,56 / 0,57 | 32,8 / 36,6 / 31,2 | 33,1 / 50,9 / 33,8 |
| 10:00, London-fix | 2836 / 774 / 385 | 24,4 / 27,9 / 21,3 | 0,56 / 0,53 / 0,53 | 0,59 / 0,60 / 0,52 | 28,2 / 31,5 / 31,2 | 37,7 / 45,2 / 19,5 |
| 14:00, Fed | 2750 / 748 / 373 | 5,2 / 3,3 / 2,9 | 0,62 / 0,76 / 0,78 | 0,67 / 0,81 / 0,71 | 11,6 / 20,1 / 13,4 | 16,0 / 17,4 / 10,7 |
| Resten | 110 034 / 30 062 / 14 950 | 7,3 / 6,6 / 6,7 | 0,73 / 0,75 / 0,68 | 0,76 / 0,78 / 0,74 | 23,2 / 24,2 / 18,0 | 24,5 / 25,2 / 20,6 |

Tabellen under viser hvor mye høyere AUC `FULL` har enn `CLOCK` på hvert sted.

| AUC, `FULL` minus `CLOCK` | 2011–2021 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|
| Alle 60-minutters starter | **+0,02** [+0,02, +0,02] | **+0,02** [+0,01, +0,03] | **+0,05** [+0,03, +0,06] |
| Slipp | +0,07 [+0,02, +0,11] | +0,02 [−0,07, +0,10] | +0,01 [−0,12, +0,15] |
| Fem minutter etter slipp | +0,10 [+0,05, +0,15] | +0,01 [−0,09, +0,10] | −0,01 [−0,17, +0,16] |
| 03:00, London-åpningen | **+0,06** [+0,03, +0,10] | −0,04 [−0,11, +0,02] | −0,02 [−0,20, +0,16] |
| 08:30 uten slipp | **+0,08** [+0,05, +0,10] | **+0,08** [+0,03, +0,14] | +0,07 [−0,03, +0,16] |
| 09:30, aksjer | **+0,03** [+0,01, +0,06] | +0,03 [−0,01, +0,07] | +0,06 [−0,00, +0,12] |
| 10:00, London-fix | **+0,04** [+0,01, +0,06] | **+0,07** [+0,02, +0,11] | −0,01 [−0,09, +0,06] |
| 14:00, Fed | **+0,05** [+0,00, +0,11] | +0,05 [−0,10, +0,21] | −0,06 [−0,21, +0,09] |
| Resten | **+0,03** [+0,02, +0,03] | **+0,03** [+0,02, +0,04] | **+0,06** [+0,04, +0,08] |

- **Slipp får ingen dom og er aldri uthevet.** Topp 10 % er bare 68 / 20 / 9 slipp, så ett eller to endrer tallene mye.
- Tallene for hvert klokkeslett er vist ved siden av, og ingen krav hviler på dem. 14:00 har med Fed-møtene. De står også under slipp.

## Hvor stor timen blir (`size`)

Tabellen viser hvor mye de tre grensene bommer, og hvor mange prosent av timene som holdt seg under hver av dem.

| Modell | Kvantiltap | Under 50 %-grensen | Under 75 %-grensen | Under 90 %-grensen |
|---|---:|---:|---:|---:|
| `CLOCK` | 0,1331 / 0,1233 / 0,1330 | 49,2 / 49,6 / 48,1 | 74,5 / 74,6 / 73,1 | 89,6 / 89,6 / 88,4 |
| `FULL` | 0,1254 / 0,1145 / 0,1195 | 49,3 / 48,4 / 49,3 | 74,2 / 73,4 / 73,7 | 89,4 / 89,1 / 88,8 |
| `TCN` | 0,1266 / 0,1143 / 0,1187 | 49,0 / 49,1 / 48,2 | 74,4 / 74,2 / 72,9 | 90,0 / 89,4 / 88,2 |
| `BLEND` | 0,1252 / 0,1138 / 0,1184 | 49,1 / 48,7 / 49,0 | 74,3 / 73,8 / 73,3 | 89,7 / 89,3 / 88,5 |

Tabellen under viser hvor mange prosent mindre hver modell bommer enn `CLOCK`.

| Kvantiltap, % bedre enn `CLOCK` | 2011–2021 | 2022–2024 | 2025–juni 2026 |
|---|---:|---:|---:|
| `FULL` | **+5,8** [+5,5, +6,2] | **+7,2** [+6,5, +7,9] | **+10,1** [+9,0, +11,4] |
| `TCN` | **+4,9** [+4,5, +5,3] | **+7,3** [+6,6, +8,0] | **+10,7** [+9,5, +12,0] |
| `BLEND` | **+5,9** [+5,6, +6,4] | **+7,8** [+7,1, +8,4] | **+10,9** [+9,8, +12,2] |

- Kvantiltapet er hvor mye de tre grensene bommer i snitt. Lavere er bedre. Grensene holder når 50, 75 og 90 % av timene er under dem.

## Hva trærne så på

Tabellen viser hvor mye av det `FULL` lærte på årene før som kom fra hver gruppe, i snitt over testårene.

| Gruppe | Andel, % |
|---|---:|
| Klokke | 23 / 19 / 18 |
| Kalender | 1 / 2 / 2 |
| Uro i gull og aksjer | 67 / 69 / 69 |
| Andre markeder | 6 / 8 / 8 |
| HMM | 2 / 2 / 2 |

- Sterkest var hvor mye gull pleier å gå på klokkeslettet (`slot_reach`), hvor ofte det ble rent på klokkeslettet (`slot_clean`), klokkeslettet i New York (`ny_minute`), klokkeslettet i London (`london_minute`), utslaget siste 30 minutter (`r30`) og
  minutter til neste åpning (`opening_in`).
- To tredeler av andelen til uro kommer fra to felter som handler om klokkeslettet: hvor mye gull pleier å gå da, målt mot H1-ATR nå (`slot_reach`, 25 / 25 / 24 %), og hvor ofte det ble rent da (`slot_clean`, 18 / 20 / 22 %). Det første blir høyt når H1-ATR er lav.
- Det viser hva modellen la vekt på, ikke at det hjalp på nye år. Det står under «Hva hver del gir».
