# CURRENT_HANDOVER — GX1

## Autoritet og arbeidssted

- Bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
- `GX1_RULES.md` er lest helt, uendret SHA256
  `2c7f0fc9e564d5986db59157dee6cc947bdfd3260f742bacc464853a28683a58`.
- `NEXT_RUN_POLICY.json` er eneste arbeidsstatus. Prosessobservasjon og eksakte
  originale terminaler/kvitteringer overstyrer prosa. Historikk finnes i Git.
- Overtakelse: branch/log, `bash scripts/gx1_handover.sh --check`, dette dokumentet
  og aktuelle policyfelt. Åpne eldre bevis bare ved konkret avvik eller ny gate.
- Root eier policy, launch og integrasjon. Ingen kildeendringer under fryst NN.

## Gjort nå

Full-context B22-mekanikk002 er COMPLETE med indre/ytre exit0 og alle seks
bookends PASS. Plan `b5562c70…`, kilde `dea7fcf07`, snapshot `22224bba…`.
PID1645090/start53582878 er borte. Alle seks globale flagg er false; gjenværende
invokasjoner er0. Den forbrukte planen skal aldri relanseres.

Hele konteksten på354550 TRAIN-rader og alle3694 faktiske source-/issue-batchhasher
ble kontrollert. Bare batch0 med96 rader og batch3693 med22 rader ble trent:
118 tekniske rader, to oppdateringer, ingen EVAL eller ekstra probe. Alle25 tellere
stemte. Ekte sistebatch bestod med A_b50/M5-side11 og alle10 F32-gradientkontroller
PASS (maks absoluttfeil5.96046e-9). H4/D1 hadde null datagradient på halen, men
AdamW-slottene gikk1→2. Positiv backbone-datagradient er et runtime-predikat;
JSON inneholder ingen egen numerisk backbone-norm.

Eget `POST_TAIL002.pt` ble publisert, fysisk lest tilbake og bundet til identiske
full10-tilstandsbevis.625 TRAIN-modi,60 ikke-persistente buffere og gradNone ble
bevart uten reset. Disse vektene er kun mekanikk og aldri MAIN-initialisator.
Runtime-rettelsen er faktisk bekreftet: bare observed_utc avvek mellom plan og
producer; alle stabile identitetsfelt var like. Ingen uavhengig tensorreload ble
utført i etterkontrollen. Guardens sluttaggregat rapporterte38 samples, GPU
47/46°C og173.19W, CPU38°C og34.495575W; ingen stop/fatal.

SOURCE409 og FINAL434 medlemmer er verifisert på separat Mac med F_FULLFSYNC og
uavhengig medlemsreadback. FINAL er112675758 bytes, arkiv-SHA
`52a4d9da5498a4d51b7e1d8ed712762e05eaa4ce759caefbfccf857aafb54c7f`.
Alle125 kildehashene, plan/resultat/terminal/claim/checkpoint/tilstandsbevis og
actual-review er kontrollert mot manifestet. Referanser står i lukket002-policy.

Forrige001 feilet før context/modell på fersk runtime-tidsstempelbinding. Original
FAIL/null-STATE, alle kvitteringer og begge fysiske backuper er bevart. Én linje
metadata ble rettet,29 fokuserte tester bestod; ingen ONLINE-/numerikkendring og
ingen ny INITIAL var nødvendig.002 bestod108 kilde-/guardtester før GPU-kjøringen.

## Full trening: kvalifisert og gjenstående

Målet er alle354550 TRAIN-rader (2021–2025), én kronologisk epoke med3694 B96-
batcher, siste22, uten shuffle/drop. Full INITIAL på alle354550 rader er allerede
COMPLETE:1385 EVAL-forwards, null oppdateringer, egne fabrikkprior-logits og
kandidatidentitet `fca8f06b…`/fabrikkstate `6e9f38dd…`/RNG `343bc9e…`.
Denne INITIAL gjenbrukes så lenge ONLINE-funksjonen er uendret.

Alle aktive genuine indikatorer er koblet til faktisk modellkonsum:318 signal,
132 kontekst, fem TF-sekvenser à256 felt,61 makrofelt og25 scalar-aliaser.
Åtte spesialistfamilier og D1/makro-kontekst beholdes. M5 får M15/H1/H4/D1-hjelp
før sitt head via familie-/TF-attention, kryss-TF-blanding og delt backbone.
Separate utgangshoder betyr ikke fem uavhengige modeller. Marginal nytte per felt
er ikke bevist. GC/MBP/M1 er ikke del av denne aktive non-GC-profilen.

Full backend er kildekvalifisert: korrekt M5_side_mean, ekte14-felts V3-adapter,
alle3694 batcher,17 checkpoints og1385 slutt-EVAL med full10- og precleanup-vakter.
Det er ikke en allerede kjørt full epoke. Tidligere R1/COLD beviste bitidentisk
neste steg/modell/AdamW/RNG ved samme numeriske kandidat; gjenbruk uendrede eiere.

MAIN-livssyklus og streng12000/11970s-profil er nå kildekvalifisert i design
`cbb16364…`/qualification `a9792a10…`:150 fokuserte tester PASS. Alle129 kilder
og kun fem vedtatte gamle kildeendringer er bundet. Modell, tapsfunksjon,
AdamW/generisk strict_restore, indikatoradapter, observer og V3-review er byte-uendret.
Faktisk builder/private preflight-guard/backend binder ble prøvd med genuin gammel
metadata og eksplisitt virtuelle nye q-/databevis/plan-/policy-/snapshot-fixtures.
Dette er kildekvalifisering, aldri faktisk dataklarering eller NN-admisjon. Alle seks
forbudstellere var0 under import, tester og metadata. Den faktiske builderen avviser
manglende databevis før plan/root/claim opprettes. Ingen MAIN-plan er publisert;
MAIN-policy er fortsatt SOURCE_PREPARATION_ONLY_NO_NN_ADMISSION/rem0/all6false.

Gjeldende resume-kandidat er eksplisitt støttet i fullmotoren med original global
prefix/cursor, suffix-tellere og de samme checkpoint-/EVAL-vaktene. Separat kanonisk
resume-guard finnes ikke; ruten feiler lukket før data/modell. En eventuell senere
recovery må bindes til autentisk eget MAIN-checkpoint og ny eksakt engangsadmisjon.
Restore-helperen er kun kilde-/fake-testet; ny native restore eller full3694-replay
påstås ikke. Uendrede R1/COLD-bevis gjenbrukes bare for de numeriske komponentene.

Gjennomgangen rettet også en konkret restorefeil utenfor try/finally og feilmerking
av OBS-suffix som batch0. Begge har fokuserte regresjonskontroller. Første testrunde
stoppet på testimport; original FAIL og alle senere kvitteringer er bevart.
Faktisk full3694-trajektorie og1385 EVAL etter læring må fortsatt måles som utfall av
første admitterte fullkjøring. Etter dataklarering trengs kildefrys, eksakt plan,
fysisk SOURCE-backup, fersk signert hostpreflight og engangsadmisjon.

Nødvendig MAIN-datagate er fortsatt NOT_QUALIFIED_KNOWN_BY_USE. For eksempel er
aktiv Treasury10y2.39 fra Apr1 ikke bevist tilgjengelig før faktisk input
2022-04-03T22:05Z; arkivpunktet viser2.38. Dette beviser ikke lekkasje.94 utvalgte
Treasury-punktbevis og153 kontrollerte CSV-verdier kvalifiserer ikke alle61 felt
per faktisk bruk eller alle revisjoner. OANDA/COT/andre klokke-/punktbevis beholdes;
ikke merk alle felt like dårlige. Ingen feltdropp, NaN-maske eller datawaiver er gitt.
Ikke gjenta lukkede arkivforsøk eller brede coverageauditer uten ny konkret grunn.

Læring hittil: to pass over20727 unike kohortrader/432 oppdateringer, ingen full
354550-epoke. Siste M5 AUC0.538809; Brier0.250250550 mot prior0.249922011;
all5 TRAIN-/årsstabilitetskrav FAIL. Senere generalisering NOT_MEASURED og
økonomisk edge UNKNOWN. En kort test er ingen generell dom etter full trening.

## Varige kjøre- og oppryddingsgrenser

- Det varige M5/MTF/26-måneders-MBP-målet og `docs/NATIVE_LEARNING.md` består.
- Én tung CURRENT-jobb gjennom capped wrapper/prosjektlås, alle eksisterende
  maskinvare-/signerte hostvakter. Lange stabile kjøringer ses til hvert15.–30.minutt.
- TEST forseglet; juni2026 er gjenbrukt utviklings-VAL. Ingen M1, GC, Entry/Exit,
  broker/live/paper/ordre/spending/promotion i denne bølgen. Ingen fast tapsgrense
  eller maksimal holdetid. Teknisk PASS/TRAIN-fit/FLAT-HOLD beviser ikke profitt.
- Alle originale inputs/checkpoints/kvitteringer/backuper beholdes. Ingen sletting.
  `full_project_retention_cleanup_20261120_001` er forbrukt med resterende0.
  DATA/RUNS ryddes bare av retention-eieren etter regel9, fersk dry-run og eksakt
  godkjent inventar; ingen nye historikkmapper.
- Bevisbase E: `/home/andre2/GX1_RUNS/GX1_NATIVE_TWENTY_STEP_QUALIFICATION_20261123_001`.
  Eksakte SHAer/kvitteringer er bundet på relevante policyfelt. Åpne ved behov.
