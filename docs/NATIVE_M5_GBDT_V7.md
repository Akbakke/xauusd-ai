# Én test på priser modellen aldri har sett, v7

27. desember 2026. Fortsetter [v6](NATIVE_M5_GBDT_V6.md). Bare retning, ingen handler.

**Status:** kjørt én gang 27.12. og talt på nytt med egen kode. **FAILED.** Modellen er lagt bort.

Brukeren sa ja 27. desember 2026 til å hente M5-gullpriser for september–desember fra OANDA, bare lesing, og til å bruke
de forseglede prisene fra 1. juli til 24. desember 2026 til én test av modellen på én time.

## Plan

- Modellen er MOVE på én time fra v3, uendret. Som i alle år før læres den opp på nytt annenhver måned, på alt siden 2010
  fram til et mellomrom før testmånedene: juli, september og november.
- Juli og august kommer fra den forseglede serien, resten hentes én gang.
- Bedømmes på snittet av de to trærne, de 10 % sikreste, alle varsler, etter hvor prisen står en time senere.

## Krav

- **SUPPORTED:** hele 95 % intervallet for treff over flaks, med uker som blokker, er over null, og prisen går i snitt
  varslets vei.
- **FAILED:** treff over flaks er null eller mindre. Da legges modellen bort.
- **UNCLEAR:** alt imellom. Da forblir den en kandidat uten bevis.
- Modellen justeres ikke på disse prisene uansett utfall. Det blir ingen ny kjøring.

Perioden er 25 uker, og feilmarginen er rundt ±4,5 poeng. Har modellen en ekte fordel på 4 poeng, blir den SUPPORTED
omtrent fire av ti ganger og FAILED omtrent én av tjue. Kan den ingenting, blir den FAILED annenhver gang og SUPPORTED
omtrent én av førti.

Kode: `gx1/audit/gbdt_sealed_test_v1.py`. Generalprøven på januar–juni 2026 skal gi samme varsler som v3.

## Resultat

| De 10 % sikreste, 1. juli–24. desember 2026 | |
|---|---:|
| Varsler | 1 321 |
| Riktig | 45,5 % |
| Over flaks, poeng [95 %] | −5,5 [−11,6, 0,8] |
| Snittbevegelse varslets vei, H1-ATR | −0,083 [−0,206, 0,052] |
| Første varsel i hver rekke, 180 stykker | 50,6 % |

- **Modellen var taus fra juli til oktober.** I to av tre runder ga prøvemånedene før testen ingen tro på modellen, og
  da varsler den ikke. Alle varslene kom i november og desember, over ni uker. November traff 51,3 %, desember 38,9 %.
- Trærne stoppet etter én og to runder. De fant altså nesten ingenting i 2026 som holdt i månedene rett etter.
- Alle barer, også de usikre: 48,8 %.
- CatBoost alene traff 54,0 %, LightGBM alene 43,4 %. Det var ikke det som skulle prøves, og er ikke et funn.
- Intervallet rører så vidt null. Testen viser ikke at modellen er dårligere enn flaks, bare at fordelen ikke var der.
- De hentede barene er like den tidligere timehentingen i alle 1 235 felles timer.

Feilmarginen ble rundt ±6 poeng, ikke ±4,5 som anslått, fordi modellen varslet i ni uker og ikke i 25.

Etter planen legges modellen bort. Den justeres ikke på disse prisene, og de er brukt opp for den.
