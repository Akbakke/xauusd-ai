# Hjelper andre markeder når hvert øyeblikk teller? v6

> **30. desember 2026:** Dømt etter den gamle regelen om treffandel. Treffandelen avgjør ikke lenger, se [NET_MOVE_JUDGE_V1.md](NET_MOVE_JUDGE_V1.md).

27. desember 2026. Fortsetter [v5](NATIVE_M5_GBDT_V5.md). Bare retning, ingen handler. Priser til og med juni 2026.

**Status:** kjørt 27.12. på brukte år og talt på nytt med egen kode uten avvik. Forkastet. MOVE på én time er kandidaten.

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

## Resultat

De 10 % sikreste, alle varsler, etter hvor prisen endte.

| Tid | Utgave | Riktig %, alle år | 2022–2026H1 | Fordel mot MOVE, alle år, poeng [97,5 %] |
|---|---|---:|---:|---|
| 1 time | MOVE | 55,7 | 54,2 | |
| 1 time | MOVE_OTHERS | 55,3 | 54,3 | −0,4 [−1,3, 0,5] |
| 2 timer | MOVE | 54,8 | 53,8 | |
| 2 timer | MOVE_OTHERS | 52,9 | 50,2 | −1,8 [−3,1, −0,5] |

- OTHERS_HELP: nei på begge tider. MOVE_OTHERS_LATE ble derfor ikke kjørt.
- **Én time er stabil:** 53,6–54,3 % fra 2022 for MOVE, MOVE_FADED og MOVE_OTHERS.
- **To timer er skjørt:** 53,8, 52,3 og 50,2 % for de samme tre. At MOVE besto på to timer i v4, kan delvis være flaks.

## Hva nå

MOVE på én time er kandidaten. Den skal ikke justeres mer på 2016–juni 2026: årene er brukt opp som bevis, og fire
endringer på rad har ikke gjort den bedre. Det neste som kan lære oss noe, er priser modellen aldri har sett. Priser fra
1. juli 2026 er forseglet, og begge tidligere unntak er brukt. Det krever et nytt ja fra brukeren.

Et halvt år er kort. Etter ukene fra 2022 blir feilmarginen rundt ±4,5 poeng, mens fordelen er rundt 4. En ekte fordel
på den størrelsen ville bare bestå omtrent fire av ti ganger.
