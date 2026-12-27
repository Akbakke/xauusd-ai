# Hjelper andre markeder når hvert øyeblikk teller? v6

27. desember 2026. Fortsetter [v5](NATIVE_M5_GBDT_V5.md). Bare retning, ingen handler. Priser til og med juni 2026.

**Status:** planen er låst. Ikke kjørt.

## Hvorfor

Tre runder med samme gullpriser har gitt samme svar: 54–56 %. Ny informasjon er det som gjenstår. Dollar mot euro og
yen, amerikansk tiårsrente, sølv og S&P 500 ligger på disk som timepriser. De ble forkastet 26.12.
([oppsett v1](NATIVE_M5_SETUPS_V1.md)), men med fasiten som hoppet over rolige øyeblikk og ikke målte retning.
Ventet svar er derfor heller nei enn ja. Forsøket gjøres én gang.

## Plan

- **MOVE_OTHERS:** MOVE med de 26 ferdige feltene fra `outside_markets_v1` i tillegg til de 61. En time brukes først når
  den er slutt, så prisene er 0–55 minutter gamle.
- 1 og 2 timer, én kjøring, alt siden 2010.
- **MOVE_OTHERS_LATE** er samme felt 28 dager forsinket. Den kjøres bare hvis MOVE_OTHERS slår MOVE, og skal da tape.

## Krav, BOTH på 10 %, per tid

- **OTHERS_HELP:** fordelen over flaks er større enn for MOVE i alle år samlet, 97,5 % intervall (to tider) med uker som
  blokker over null, og ikke mindre enn MOVE i verken 2016–2021 eller 2022–juni 2026.
- FINDS_DIRECTION og MOVES_THAT_WAY må også være ja, og MOVE_OTHERS_LATE må være svakere.

Bare forskning på historiske priser. Ingen aktiv profil endres. Bestått er et spor, ikke et bevis.
