# Retning med LightGBM og CatBoost, v1

> **30. desember 2026:** Dømt etter den gamle regelen om treffandel. Treffandelen avgjør ikke lenger, se [NET_MOVE_JUDGE_V1.md](NET_MOVE_JUDGE_V1.md).

27. desember 2026. Brukeren går bort fra dype nett til trær med streng bremsing, ATR-skalert
fasit, renset walk-forward og SHAP. Så, samme dag: «Vi skal ikke legge inn trade nå, men heller
konsentrere oss om markedsretningen». Bare M5-stolper til og med juni 2026. Ingen TEST eller ordre.

**Status:** kjørt 27.12. på brukte år. Avløst av [v2](NATIVE_M5_GBDT_V2.md) etter ny ordre fra brukeren.

## Plan, låst før første resultat

- **Fasit.** Fra sluttkursen: hvilken side nås først, like langt opp og ned? 1 time: 0,75 H1-ATR.
  4 timer: 1,5 H1-ATR. Samme fasit som dagens modell. Nås ingen, eller begge i samme stolpe,
  læres raden ikke, men varselet dømmes også etter hvor prisen endte. Fasit over helgen er ute.
- **Felt.** De 61 feltene. Alle er forholdstall. Testen dobler prisen og får samme felt.
- **Deling.** To måneder prøve om gangen fra januar 2016 til juni 2026, 63 ganger. De tre siste
  månedene før prøven setter sannsynlighet og grense, de tre før der stopp og feltvalg, resten er
  læring. Mellom alle delene er det 96 stolper: lengste horisont pluss 48.
- **Historikk.** 24 måneder som brukeren ba om, 60 måneder og alt siden 2010. Lange løp tynnes til
  60 000 rader, jevnt i tid. Tidligere traff de 2 % sikreste 54 % med to år og 67 % med fem eller mer.
- **Modeller.** LightGBM (dybde 3) og CatBoost (dybde 4). Hver rad læres også opp ned med motsatt
  svar. Vekt etter hvor lite fasiten overlapper andre. Sannsynligheten får bare helling, uten
  konstant, så et kvartal med oppgang ikke blir en tro på opp.
- **Feltvalg.** SHAP og permutasjon på stoppmånedene i hver runde. De 18 beste beholdes, og nesten
  like felt (over 0,9) hoppes over. Aldri valgt med prøvetall.
- **De 10 % sikreste.** Grensen kommer fra kalibreringsmånedene, ikke fra prøven.
- **Målestokk.** TODAY er versjon 2 av den selektive modellen, med lagrede varsler på de samme radene.
- **Krav, BOTH_CHOSEN** (snittet av de to med valgte felt), per historikk og tid:
  - FINDS_DIRECTION: de sikreste treffer over flaks med hele 95 % intervallet over uker over null i
    både 2016–2021 og 2022–2026H1, og over null i minst ni av elleve år.
  - BETTER_THAN_TODAY: fordelen over flaks er større enn hos TODAY, 99,17 % intervall over uker
    (seks forsøk) helt over null.

Flaks er tilfeldige varsler med samme andel opp i samme år. Årene er brukt mange ganger før.
Bestått er derfor et spor som trenger nye priser, ikke et bevis.

## Handler er lagt til side

`gx1/gbdt/trades.py` har trippel barriere på ekte bud og ask, én handel om gangen og resultat i R.
Den er testet, men ingenting bruker den. 600 tilfeldige handler fra 2016 er talt på nytt med egen
kode uten avvik. En handel på en vilkårlig stolpe taper i snitt 0,17 R på én time og 0,09 R på fire.

## Resultat

Treff i prosent blant de 10 % sikreste, snittet av de to med valgte felt.

| Horisont | Måneder | Treff | Finner retning | Bedre enn i dag |
|---|---|---:|---|---|
| 1 time | 24 | 55,1 | ja | nei |
| 1 time | 60 | 55,6 | ja | nei |
| 1 time | alt | 56,2 | ja | nei |
| 1 time | dagens modell | 61,8 | | |
| 4 timer | 24 | 54,9 | ja | nei |
| 4 timer | 60 | 56,0 | ja | nei |
| 4 timer | alt | 57,2 | ja | nei |
| 4 timer | dagens modell | 61,3 | | |

Koden for v1 ligger i `93df0c7ae`.
