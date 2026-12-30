# Hvor langt fram ser modellen best? v4

> **30. desember 2026:** Dømt etter den gamle regelen om treffandel. Etter den nye dommeren tjener varslene herfra ikke mer enn spreaden, se [NET_MOVE_JUDGE_V1.md](NET_MOVE_JUDGE_V1.md).

27. desember 2026. Fortsetter [v3](NATIVE_M5_GBDT_V3.md). Bare retning, ingen handler. Priser til og med juni 2026.

**Status:** kjørt 27.12. på brukte år og talt på nytt med egen kode uten avvik. 2 timer består begge kravene. Fortsetter i [v5](NATIVE_M5_GBDT_V5.md).

## Hvorfor

MOVE besto på én time og ikke på fire. Treffet falt når tellingen startet senere. Retningen kan altså være tydeligst
kort fram i tid. Det er en antakelse, og den prøves her.

## Plan

- MOVE med samme oppskrift som i v3, på **30 minutter** og **2 timer**. Ingenting annet endres, bortsett fra at
  mellomrommet mellom delene følger den lengste tiden, som alltid.
- Én kjøring, alt siden 2010.

## Krav, BOTH på 10 %, per tid

- **FINDS_DIRECTION** og **MOVES_THAT_WAY** som i v3. TODAY har ingen varsler på disse tidene og er ikke med.
- Begge må være ja for at en ny tid skal bli et spor ved siden av én time.

## Sidespørsmål

Blir varslene på én time bedre når 30 minutter og 2 timer heller samme vei? Regnes ut etterpå og avgjør ingenting.

Årene er brukt mange ganger før. Bestått er et spor som må prøves på nye priser, ikke et bevis.

## Resultat

De 10 % sikreste, alle varsler, etter hvor prisen endte. Bevegelse er snittet varslets vei i H1-ATR.

| Tid | Riktig % | 2016–2021 | 2022–2026H1 | Bevegelse | Bevegelse 2022–2026H1 |
|---|---:|---:|---:|---:|---:|
| 30 minutter | 55,2 | 56,1 | 53,5 | 0,041 | 0,009 |
| 1 time (v3) | 55,7 | 56,3 | 54,2 | 0,061 | 0,029 |
| 2 timer | 54,8 | 55,3 | 53,8 | 0,094 | 0,074 |
| 4 timer (v3) | 54,0 | 54,9 | 52,8 | 0,139 | 0,137 |

- **2 timer:** FINDS_DIRECTION ja, MOVES_THAT_WAY ja, over flaks 11 av 11 år.
- **30 minutter:** FINDS_DIRECTION ja, 11 av 11 år. MOVES_THAT_WAY nei: nesten ingen bevegelse etter 2021.
- **Sidespørsmålet:** når varslet er sikkert på alle tre tidene, er 58,0 % av 20 615 varsler riktige én time fram.
  Det er omtrent det én time alene gir når den er like kresen (5 %: 57,2 %, 2 %: 59,1 %). Enighet gir altså lite nytt.

## Det sterkeste mønsteret er i ferd med å forsvinne

Sett etterpå, på samme år. Varsler på én time, laget 16–17 New York-tid, rett før dagspausen:

| 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026H1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 72,2 | 68,9 | 73,4 | 77,8 | 73,3 | 64,3 | 72,6 | 71,4 | 60,3 | 54,3 | 28,3 (53 varsler) |

- Det er likt på bid og ask hver for seg, og 67,1 % med fem minutters forsinkelse. Spreaden forklarer det ikke.
- Uten varslene 15–17 New York er én time 54,4 % i alle år og 53,2 % fra 2022 (95 % 51,7 til 54,7).
- Modellen lærer likt av alle år siden 2010 og fortsetter derfor å tro på et mønster som svekkes.
