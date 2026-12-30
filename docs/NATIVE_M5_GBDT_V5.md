# Skal nyere år telle mer? v5

> **30. desember 2026:** Dømt etter den gamle regelen om treffandel. Treffandelen avgjør ikke lenger, se [NET_MOVE_JUDGE_V1.md](NET_MOVE_JUDGE_V1.md).

27. desember 2026. Fortsetter [v4](NATIVE_M5_GBDT_V4.md). Bare retning, ingen handler. Priser til og med juni 2026.

**Status:** kjørt 27.12. på brukte år og talt på nytt med egen kode uten avvik. Forkastet, MOVE beholdes. Fortsetter i [v6](NATIVE_M5_GBDT_V6.md).

## Hvorfor

MOVE er svakere etter 2021, og det sterkeste mønsteret, timen før dagspausen, har falt siden 2024. MOVE lar 2010 telle
like mye som i fjor. Tesen er at modellen slipper døde mønstre raskere når gamle år teller mindre.

## Plan

- **MOVE_FADED:** MOVE med halveringstid 36 måneder, tallet som lå i den låste metoden fra før. Ingenting annet endres,
  bortsett fra at mellomrommet mellom delene er 24 M5-barer kortere for én time enn i v3.
- 1 og 2 timer, én kjøring, alt siden 2010. Ingen andre halveringstider prøves.

## Krav, BOTH på 10 %, per tid

- **BETTER_LATELY:** fordelen over flaks i 2022–juni 2026 er større enn for MOVE i v3 og v4. Hele 97,5 % intervall
  (to tider), med uker som blokker, over null.
- FINDS_DIRECTION og MOVES_THAT_WAY som før må også være ja. Ellers beholdes MOVE.

2022–2026 er sett på mange ganger, og tesen er laget etter å ha sett dem. Bestått er et spor, ikke et bevis.

## Resultat

De 10 % sikreste, alle varsler, etter hvor prisen endte.

| Tid | Utgave | Riktig %, alle år | 2022–2026H1 | Fordel mot MOVE i 2022–2026H1, poeng [97,5 %] |
|---|---|---:|---:|---|
| 1 time | MOVE | 55,7 | 54,2 | |
| 1 time | MOVE_FADED | 54,6 | 53,6 | −0,9 [−2,5, 0,7] |
| 2 timer | MOVE | 54,8 | 53,8 | |
| 2 timer | MOVE_FADED | 53,8 | 52,3 | −1,2 [−3,9, 1,4] |

- BETTER_LATELY: nei på begge tider. På 2 timer faller også FINDS_DIRECTION og MOVES_THAT_WAY.
- Retningen på forskjellen er den samme på 10, 5 og 2 %. Tesen er forkastet: mye historie er bedre enn fersk historie.
- Mønsteret før dagspausen ble heller ikke sluppet raskere: 55,1 % fra 2024, mot 55,2 % for MOVE.
