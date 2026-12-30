# Retning der hvert øyeblikk teller, v3

> **30. desember 2026:** Dømt etter den gamle regelen om treffandel. Etter den nye dommeren tjener varslene herfra ikke mer enn spreaden, se [NET_MOVE_JUDGE_V1.md](NET_MOVE_JUDGE_V1.md).

27. desember 2026. Fortsetter [v2](NATIVE_M5_GBDT_V2.md). Bare retning, ingen handler. Priser til og med juni 2026.

**Status:** kjørt 27.12. på brukte år og talt på nytt med egen kode uten avvik. MOVE på én time består alle tre kravene. Fortsetter i [v4](NATIVE_M5_GBDT_V4.md).

## Hvorfor

Fasiten til nå spør hvilken side som nås først, og hopper over øyeblikk der ingen side nås. Bare rundt 28 % av
de sikreste varslene blir avgjort. Der traff dagens modell 62 %. Over alle varslene endte prisen riktig vei i 49,5 %
på én time og 48,6 % på fire. Ingen vet på forhånd hvilke øyeblikk som blir avgjort. Modellen har altså lært
hvilken side et stort utslag kommer på, ikke hvor prisen er på vei.

Noe er likevel ekte: på én time gikk prisen i snitt 0,035 H1-ATR varslets vei (95 % 0,023 til 0,048). Det er lite.

## Plan

- **END:** fasiten er fortegnet på bevegelsen fra sluttkurs til tiden er ute, 1 og 4 timer. Alle øyeblikk er med.
- **MOVE:** samme fasit, men hver rad teller etter hvor langt prisen gikk, høyst 3 H1-ATR.
- Resten er som LIKE_TODAY i v2: alt siden 2010, 61 felt, 15 blader, ingen vekt for overlapp eller alder. Det var
  den sterkeste i v2, og er altså valgt på brukte år.
- TODAY dømmes på nøyaktig samme måte: alle varsler, etter hvor prisen endte.

## Krav, BOTH på 10 %, per fasit og horisont

- **FINDS_DIRECTION:** treff over flaks for alle varsler, hele 95 % intervallet over null i både 2016–2021 og
  2022–juni 2026, med uker og med måneder som blokker, og over null i minst ni av elleve år.
- **MOVES_THAT_WAY:** snittbevegelsen varslets vei, uten årets vanlige drift, har samme intervaller over null.
- **BETTER_THAN_TODAY:** større fordel over flaks enn TODAY, 98,75 % intervall (fire forsøk) over null.

Årene er brukt mange ganger før. Bestått er et spor som må prøves på nye priser, ikke et bevis.

## Resultat

De 10 % sikreste, alle varsler, etter hvor prisen endte. Bevegelse er snittet varslets vei i H1-ATR.

| Fasit | Riktig % | 2016–2021 | 2022–2026H1 | Bevegelse | Bevegelse 2022–2026H1 |
|---|---:|---:|---:|---:|---:|
| END, 1h | 57,2 | 58,3 | 55,6 | 0,035 | 0,014 |
| MOVE, 1h | 55,7 | 56,3 | 54,2 | 0,061 | 0,029 |
| END, 4h | 55,3 | 56,4 | 53,7 | 0,033 | 0,024 |
| MOVE, 4h | 54,0 | 54,9 | 52,8 | 0,139 | 0,137 |
| TODAY, 1h | 49,5 | 49,7 | 49,1 | 0,035 | 0,033 |
| TODAY, 4h | 48,6 | 48,5 | 48,7 | 0,043 | 0,052 |

| Fasit | FINDS_DIRECTION | MOVES_THAT_WAY | BETTER_THAN_TODAY | År over flaks |
|---|---|---|---|---|
| END, 1h | ja | nei | ja | 11 av 11 |
| MOVE, 1h | ja | ja | ja | 11 av 11 |
| END, 4h | nei | nei | ja | 10 av 11 |
| MOVE, 4h | nei | nei | ja | 6 av 11 |

## Forsøk på å felle MOVE på én time

Etterpå, på samme brukte år. Dette avgjør ingenting, men viser hva funnet tåler.

- **Forsinkelse:** 55,1 % når tellingen starter fem minutter senere, 54,1 % etter et kvarter. Det er ikke bare støy i siste pris.
- **Bid og ask hver for seg:** 55,6 og 55,7 %. **Uten overlapp:** 55,3 % av 12 428 varsler.
- **Enkel regel:** å gå mot siste 5–60 minutter gir 52,4–52,6 % og nesten ingen bevegelse. Modellen går ofte mot siste
  bevegelse, men vet mer enn det.
- **Tid på døgnet:** sterkest 20–22 UTC, 65–68 %. Uten 20–24 UTC er den 54,3 %.
- **Svakhet:** treff og bevegelse er lavere etter 2021. Første halvår 2026 er 51,8 % av 1 360 varsler.
- **END treffer oftere, men tar feil av de store bevegelsene:** 48 % ved 1–2 ATR og 34 % over 2 ATR. MOVE er 56–57 % der.
  Derfor er MOVE det beste sporet, selv om END har høyere treff.
- Fire timer består ikke. MOVE var under halvparten riktig i 2019, 2020, 2022 og 2023.
