# Sensorrettelser og målt læringsdiagnose, 12.12.2026

Arbeidet gjelder CURRENT, branch `work/gx1-current`. Aktuell status står bare i
NEXT_RUN_POLICY.json og CURRENT_HANDOVER.md. Dette er sluttvurderingen av den
avgrensede sensorrettelsen, ikke fullføring av GX1s langsiktige forskningsmål.

## Rettet og testet

- Stale current_stage/known_limits/next_action/training_campaign og systemkart
  er avstemt med fullført 7250-output SCI. Historiske produsentidentiteter er
  bevart; dagens kilde er ikke ommerket til original SCI-kilde.
- Full-256 future-perturb-dekning er utvidet til M5/M15/H1/H4/D1 med aktive
  produksjonseiere. Original M5-fixture/seed/cutoff/trendkontroll er bevart.
  Alle fem caser PASS/26,95s. Dette er syntetisk prefixinvarians, ikke full
  historisk kalender/asof/vintage-kvalifisering.
- Diagnose001 stoppet før første restore/forward/VJP fordi effektive seed-flagg
  ble sendt til en kontroll som krever autentisert runtime-metadata. Minste
  rettelse sender planens allerede validerte metadata til restore og bevarer
  effektive flagg separat. Ekte schema/kompatibilitetskontroll er uendret.
  219 fokuserte caser PASS/11,34s; inkluderer ekte runtime-validator,
  orkestrering med tre syntetiske restores og consumed001-avvisning.
- Nativefeatureproviderens originale SHA er eksplisitt bundet. Alle 45
  numeriske model/provider/loss/input-eiere matcher original SCI.
- De seks SMC-aliasene er avklart i
  [SMC_ALIAS_OWNERSHIP_REVIEW_20261212.md](SMC_ALIAS_OWNERSHIP_REVIEW_20261212.md).
  Semantisk harmonisering er en uanvendt designkandidat, ikke en bevist
  modellfeil eller årsak til svak prisrangering. Original ruting er beholdt.

## Genuine frosne målinger

Kalender-/QUIET-audit001 er COMPLETE og fysisk SOURCE/FINAL/Mac-verifisert.
15 rene kjernekontroller og 8 caller-kontroller PASS. Innenmåned UP-logit-AUC
på TRAIN er 0,513878–0,535694, parvektet; alle 288 lead er over 0,5 og begge
klasser finnes i alle 60 måneder. Positive måneder varierer 39–56/60 per lead.
Månedsforskjeller forklarer dermed ikke hele det svake TRAIN-signalet.

QUIET-NLL/Brier bedres mot begge originalpriorer på alle 5×288 lead i begge
støttevisninger. D1 har 13 lead uten QUIET-fasit; disse er ikke dokumentert
QUIET-gjenkjenning. Binær recall er nær null. Persistens vinner enkelte korte
H1/H4/D1-lead. Positiv proper-skill er ikke bevist FLAT/HOLD-selektivitet.

Separat eksakt diagnose002 er COMPLETE/consumed på kildecommit
`1283ca47f39e9c81ae98d24846338a85ee2a98ad`. Tre originale SCI-checkpoints ved
cursor256/2048/3694, fem kildefaste B96-paneler, 15 forwards/1440 forwardrader,
45 VJP og null updates/fits/TEST. Alle 348 kildeeiere, policy og inputbookends
bestod; full10-checkpoints, RNG og modi er bevart. Runtimefasen tok 268,822s.
SOURCE388 og FINAL20 er fysisk Mac-verifisert; innrømmede policybytes80905045
ble separat bevart før statuslukking. Den forbrukte plan001 relanseres aldri.

## Hva diagnosen faktisk viser

- P_UP-middel på samme paneler flytter 51,6332 → 43,6283 → 56,9914 prosent.
  FINAL velger UP i 99,3659 prosent av kjente panelpar. Det er betydelig
  sannsynlighetsdrift, ikke monoton kalibreringsforbedring.
- Panel923 er allerede sett ved2048. NLL flytter 0,754611 → 0,623516 →
  0,752359, mot prior0,717679. Fra2048 tilFINAL forverres NLL/Brier/MSE på
  alle126 støttede lead, mens mye rangering beholdes. Panel0 og flere andre
  henter seg inn igjen. Universell monoton representasjonsglemsel er ikke vist.
- Hjelpetapsgradientens delte L2 er større enn prisgradientens i13/15
  observasjoner; cosine er negativ i8/15. To tidlige panelobservasjoner har
  råtotalgradient lokalt mot pristapets gradient; ingen FINAL-observasjon har
  dette tegnet. Lokal eval-geometri rekonstruerer ikke historisk AdamW-skade.
- Både vekter og biaser er endret. Eksplisitte biasendringer alene kan høyst
  flytte P_UP-middel2,0650pp, mens FINAL-panelene flyttes2,5768–4,9236pp fra
  egen factory. Lært W*h må bidra, men kan være nær konstant. Det beviser ikke
  nyttig mønstergjenkjenning.
- Alle1320 ruteobservasjoner har finite positive aktiverings-RMS, og alle3960
  komponent/rute-VJP-er er koblet med positiv L2. Ingen hel død/frakoblet
  familie/TF-gren er målt. Enkelte koordinater er null; kontakt er ikke nytte.
- Lokal session/regime-softmax øker72,60 → 91,40 → 97,10 prosent. Tokenet er
  etter cross-family attention og kan inneholde andre familiers informasjon.
  Dette er ikke 97 prosent kalenderandel i hele modellen. Alle fem TF og
  parallelle residualbaner er aktive; gates er ikke kausal feature importance.

Bare480 unike issues (0,13538 prosent TRAIN) inngår. Utvalget har90831 kjente
issue/lead-par og85,8154 prosent UP. Positive panelresultater opphever derfor
ikke full TRAINs negative primære prisskår. Prefixcheckpointene bruker hele
TRAINs normalisering/priorer; dette er ingen uavhengig OOF/DEV-validering.

## Konklusjon og neste metodegrense

Full TRAIN: accuracy52,8206 prosent mot alltidUP52,7982 prosent; NLL0,697515
mot0,693725 og Brier0,502243 mot0,498531. Svak rangering og oppoverkalibrering
forklarer den lille observerte merverdien. Eksakt årsak i læringsmetoden er
fortsatt ikke entydig isolert. Én passering beviser verken konvergens,
kapasitetsgrense eller fravær av markedssignal.

Ingen vilkårlig tapsvekt, PCGrad, flate gates, terskel, horisont eller
checkpointvinner er innført. Ingen prediktiv funksjonsrettelse ble isolert som
nødvendig av disse målingene. Neste metodeendring må isolere én konkret
mekanisme i en matchet, forhåndsbundet kontroll; ny ONLINE-funksjon krever egen
INITIAL, og ny fit krever egen eksakt teknisk kvalifisering og admisjon.
Denne bølgen autoriserer ingen ny fit eller serie med forsøk.

Alle genuine familier og fem TF, UNKNOWN, M1/GC-grensene og TEST-seglet er
bevart. Juni2026 er gjenbrukt DEV; TEST fra juli er forseglet. Senere
generalisering og handelsøkonomi er ubevist. Ingen live/paper, broker, ordre,
spending eller promotion. Den avgrensede sensorrettelsen er fullført.

## Bevisbinding

E=`/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
002 PLANc5b61fbf, RESULT576ac591, TERMINALc7831877, GRADIENT_DIAGNOSISf8f96415.
SOURCEmanifest8440c253/receipt689d02d9; FINAL08892eab/e6a352e2.
Kalender/QUIET REPORT99145ab2, review363e2c62; FINALf0741f64/3ef53c0c.
Uavhengige PROGRESSION/GRADIENT/PATHWAY_REVIEW.json/txt ligger under E med
002-prefiks. Reviewbundlemanifestb01dd350/receipt46bf734b bevarer10 artefakter,
inkludert femsiders PDF og parserkilder. Full SHA står i policy/artefaktene.
PDF: GX1_BACKUP/GX1_SENSOR_20261212/GX1_rettelser_og_laringsdiagnose_2026-12-12.pdf,
SHA9ee3b1a5c322cf98ad0c22faad12aed633946d7c95f4a869702eab238dd17f8b.
Alle fem sider er rendret og visuelt kontrollert uten klipp eller overlapp.
