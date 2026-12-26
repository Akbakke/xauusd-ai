# Grunnmuren for retning, v1

26. desember 2026. Brukerens ordre: grunnmuren skal være klar før de store
modellene trenes. Alt under er målt på gjenbrukte år. Ingen TEST.

**Konklusjon.** De lagrede indikatorene er riktig regnet. Dagens 61 felt i
`native_m5_selective_direction_v1` beholdes, for ingen tillegg slo dem. Nye
nettverk skal lese `gx1.features.lean_direction_inputs_v1`. T1s Transformer
ble aldri trent på retningsfasiten og sier derfor lite om hva den kan.

## Kontroll av indikatorene

- To uavhengige utregninger fra råpris. En agent gjenskapte alle 1 280 felt
  på fem tidsrammer, 261 signalfelt og 75 kontekstfelt. Integrator gjenskapte
  42 vanlige indikatorer, nivåer, svingpunkter, divergens, strukturbrudd,
  sweeps og trendlinjer. Ingen gale verdier funnet.
- Retning i enkeltfelt finnes mest kl. 22–06 UTC, noe kl. 06–12 og lite
  kl. 12–22. EMA virker hele døgnet, men markedet følger den mest om natten.

## Slanket inndatasett

- 200 av 1 280 kolonner er ute. De var konstante eller kunne gjenskapes av
  felt som blir igjen. 75 kontekstfelt og 224 signalfelt var kopier.
- Manglende nivå, linje eller retest var lagret som avstand 0, altså likt
  «prisen står på nivået». Nå er 0 bare «finnes ikke», og 1 er «på nivået».
- Årlig fremover 2019–2024, endring i AUC-poeng med ukeblokkintervall:

| Leser | Bare fjernet | Fjernet og rettet |
|---|---|---|
| Lineær | −0,26 [−0,53, −0,03] | −0,02 [−0,44, +0,39] |
| Lite nevralt nett | −0,23 [−0,67, +0,19] | +0,07 [−0,49, +0,57] |

Det lagrede 256-feltsprofilet er uendret, fordi fryst T0 og T1 er bundet til
det. Ingen gammel kode eller evidens er slettet.

## Flere felt hjalp ikke

Samme tremodell, 2016–2026H1. Første linje er 61 felt, resten er tillegg.

| Grunnmur | 10 % sikreste | Endring | 2 % sikreste |
|---|---|---|---|
| 61 felt | 60,2 | | 66,9 |
| + 69 felt for økt, dag, uke og vindu | 58,7 | −1,53 [−2,75, −0,22] | 63,4 |
| + M5-linjer med 96 stolper | 59,3 | −0,96 [−2,23, +0,33] | 64,8 |
| Samme 130 felt, én modell per økt | 60,5 | +0,26 [−1,58, +2,07] | 65,9 |

Det forhåndssatte kravet ble ikke nådd. En første kjøring hadde to feil i de
nye feltene, New York-åpning og alder på vindustopp. Tallene over er etter
retting, og konklusjonen er den samme. Agenten prøvde i tillegg 120 felt i 14
grupper mot de 61 uten målbar gevinst.

MultiRocket og HYDRA, trent fra 2010, ga 53,7 og 54,0 % på de 10 % sikreste.
Sammen med trærne ble det 59,5 %. Sterkeste demping ble valgt nesten hvert år,
og bankene ser ikke klokken, så de er ikke ferdig optimalisert.

## Treningsmålet i T1

T1 er et avlesningslag på 128 frosne tall fra F22R, F23R og F24R. Disse
nettverkene ble trent i ett gjennomløp på tre andre mål: første og motsatt
kryssing av kursen etter fem minutter, og sluttkursens side i opptil 24 timer.
Målt tap i F24R var 1,72, 2,86 og 0,60. Første side av ±0,75 H1-ATR, som T1
dømmes på, inngikk aldri. HYBRID_T-planen sier «Frozen» og «No refit».

Neste riktige prøve er derfor en Transformer trent direkte på retningsfasiten
med lang historikk. `long_history_networks_v1` gjør det for prisbaner og de 61
feltene, men er ikke kjørt.

## Kjente mangler

- M5-trendlinjene i det lagrede settet ser 16 stolper og finnes på omtrent
  10 % av dem. Signalfeltene har 96 stolper og følger med i det slanke settet.
- `dist_to_*_hi/lo` gir nærmeste veke. H4 og D1 har mange linjer samtidig.
  Squeeze er på 69–82 % av tiden. Volumfelt følger mest klokken.
- 292 kolonner viste ingen nytte i små trær. De beholdes, siden nevrale nett
  ikke er prøvd skikkelig.
- Dagens modell bruker søndagsstubben som gårsdag på mandager. D1 EMA200 er
  upresis i 2010–2011. Modellen er fryst mens prognoseloggen går.
- Det slanke settet finnes bare for radene i DECADE, fra desember 2014.
- Fire tester i `test_gx1_capped_execution.py` feiler. De feilet likt på
  `14df939a0`, før dette arbeidet.

Bevis: `LONG_HISTORY_BANKS_20261226_001`, `DIRECTION_FOUNDATION_STUDY_20261226_001`
og `_002` under `GX1_RUNS`. Kode: `gx1/audit/direction_foundation_study_v1.py`.
