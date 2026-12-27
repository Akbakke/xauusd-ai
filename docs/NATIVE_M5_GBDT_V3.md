# Retning der hvert øyeblikk teller, v3

27. desember 2026. Fortsetter [v2](NATIVE_M5_GBDT_V2.md). Bare retning, ingen handler. Priser til og med juni 2026.

**Status:** planen er låst. Ikke kjørt.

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
