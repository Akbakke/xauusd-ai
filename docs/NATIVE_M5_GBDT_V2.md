# Ren retning med felt valgt i hver runde, v2

> **30. desember 2026:** Dømt etter den gamle regelen om treffandel. Treffandelen avgjør ikke lenger, se [NET_MOVE_JUDGE_V1.md](NET_MOVE_JUDGE_V1.md).

27. desember 2026. Brukeren låste metoden for feltvalg, terskler, vinduer og sammenslåing. Så, samme dag:
«vi skal jo ikke konsentrere oss om handler nå, vi skal finne retning!» Derfor ingen spread, gevinst, stopp
eller R her. `trades.py` ligger parkert. Bare priser til og med juni 2026.

**Status:** kjørt 27.12. på brukte år og talt på nytt med egen kode uten avvik. Fortsetter i [v3](NATIVE_M5_GBDT_V3.md).

## Metode

1. **Fasit:** hvilken side nås først, like langt opp og ned? 0,75 H1-ATR innen 1 time, 1,5 innen 4 timer.
   Samme fasit som dagens modell. Varsler der ingen side nås, dømmes også etter hvor prisen endte.
2. **Feltvalg i hver runde:** tvillinger ut, rangkorrelasjon over 0,85 i læringsdelen. Så er CatBoost med
   symmetriske trær dommer: de 18 feltene med størst SHAP på måneder den ikke lærte av. LightGBM og
   CatBoost trener på nøyaktig de samme feltene.
3. **Terskler for 10, 5 og 2 %** kommer fra de tre månedene før prøven, aldri fra prøven.
4. **To vinduer:** 24 og 60 måneder, 96 stolper mellom delene. Med 60 måneder teller en stolpe som er
   36 måneder gammel halvparten.
5. **Snittet av rang:** hver modells skår blir plassering blant skårene fra de tre månedene. Da teller begge
   like mye. Så kalibreres snittet til sannsynlighet, uten konstant, så oppgang ikke blir en vane.

## Krav, BOTH på 10 %, per vindu og horisont

- **FINDS_DIRECTION:** treff over flaks med hele 95 % intervallet over null i både 2016–2021 og
  2022–juni 2026, når hele uker trekkes og når hele måneder trekkes, og over null i minst ni av elleve år.
- **BETTER_THAN_TODAY:** større fordel over flaks enn dagens modell, 98,75 % intervall (fire forsøk) over null.

Flaks er tilfeldige varsler med samme andel opp i samme år. 5 og 2 % vises, men avgjør ikke.

## Hvorfor er dagens modell bedre? Avgjør ikke

v1 med 24 og 60 måneder traff 55–56 % på de sikreste mot 61–62 % for dagens modell. Det var kjent da denne
delen ble skrevet. Dagens modell lærer av alt siden 2010, med 15 blader, alle felt og uten vekt for overlapp.
Med 60 måneder kjøres EVEN_WEIGHTS, DEEPER og ALL_FIELDS, én endring hver, og ALL_THREE. LIKE_TODAY er alle
tre med alt siden 2010, 150 000 rader og uten tidsvekt. En vinner her er en ny hypotese på brukte år.

Årene er brukt mange ganger før. Bestått er et spor som må prøves på nye priser, ikke et bevis.

## Resultat

Prosent riktig blant de 10 % sikreste, snittet av de to. «Avgjort» er varsler der en side ble nådd. «Alle» er alle
varsler: siden som ble nådd, eller hvor prisen endte når ingen ble nådd. Bare etter hvor prisen endte er TODAY 49,5 %
på én time og 48,6 % på fire.

| Utgave, måneder | 1 t avgjort | 1 t alle | 4 t avgjort | 4 t alle |
|---|---:|---:|---:|---:|
| LOCKED, 24 | 54,0 | 47,9 | 53,8 | 48,2 |
| LOCKED, 60 | 54,9 | 48,0 | 55,2 | 48,2 |
| EVEN_WEIGHTS, 60 | 58,9 | 48,7 | 57,2 | 46,9 |
| DEEPER, 60 | 55,5 | 48,0 | 55,3 | 47,5 |
| ALL_FIELDS, 60 | 55,5 | 48,3 | 56,5 | 48,9 |
| ALL_THREE, 60 | 60,4 | 49,6 | 58,9 | 48,0 |
| LIKE_TODAY, alt | 61,0 | 50,3 | 64,4 | 49,1 |
| TODAY | 61,8 | 50,1 | 61,3 | 49,3 |

Kravet: 24 måneder 1h: FINDS_DIRECTION ja, BETTER_THAN_TODAY nei; 24 måneder 4h: FINDS_DIRECTION nei, BETTER_THAN_TODAY nei; 60 måneder 1h: FINDS_DIRECTION ja, BETTER_THAN_TODAY nei; 60 måneder 4h: FINDS_DIRECTION ja, BETTER_THAN_TODAY nei.

- Vekten for overlapp kostet mest. Uten den, med dypere trær, alle felt og alle år er trærne på høyde med TODAY.
- Feltvalget hjalp ikke: alle 61 felt var like godt eller litt bedre enn 18.
- **Kolonnen «alle» endrer bildet.** Bare 28–45 % av varslene blir avgjort, og det kan ingen vite på forhånd.
  Over alle varsler er treffet omtrent halvparten eller lavere, også for TODAY.
