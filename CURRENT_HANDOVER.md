# CURRENT HANDOVER — GX1, 05.12.2026

## Start her

Eneste arbeidsrepo er `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Les GX1_RULES.md helt, branch/log og kjør `bash scripts/gx1_handover.sh --check`.
NEXT_RUN_POLICY eier status; prosesser og faktiske kvitteringer overstyrer prosa.
Mac og andre worktrees er lagring. Bevar33utracked `configs/research/NATIVE_TA_OOF_*`;
disse gir forventet BLOCK_DIRTY_WORKTREE. OPEN_QUALIFICATION_REQUIREMENTS er ingen
universell fit-PASS. Ingen ny tung jobb følger av denne overleveringen.

## Aktivt mål1–4: dependency-diagnose og én kandidat

Status: H4_DEPENDENCY_SOURCE_QUALIFIED. Brukeren05.12 bestiller hvorfor
retningskoblingen svikter, minste dokumenterte rettelse, én kvalifisert kandidat
og evaluering. Flere avgrensede agenter er i bruk; root eier policy og launch.
Brukeren har eksplisitt åpnet ÉN kvalifisert treningskandidat ETTER diagnosen.
Ingen parametersøk, flere kandidater, automatisk refit eller TEST følger.
Alle seks globale porter er fortsattfalse; ingen aktiv/forberedt plan nå.

Ny eier `current_work.direction_low_adverse_work.next_H4_dependency` binder
H4_DEPENDENCY_DESIGN_20261205_001.json og SOURCE_QUALIFICATION_20261205_001.json.
63fokuserte tilfeller bestod:34pure og29worker;23direkte berørte tidligere
kontroller er gjenbrukt i denne kjøringen, øvrige beståtte tester ikke gjentatt.
Originale teststdout er bevart som verktøykvitteringer/attestasjon i kvalifikasjonen.
Faktisk metadataforløp bestod med alle payloads/modellkonstruksjoner sperret.
Tre fullførte foreldre(linear,temporaldata,contribution) har SOURCE/FINAL-binding.
Nye par-/klasse-/månedsidentiteter erstatter gammel6264kolonnesammendrag i én
ny null-fit-kjøring; ingen dobbel matrix-/gruppepass. Samme sjuNPZ/åtteåpninger/
78dekodinger,70579rader/736batcher, producer12G/512M/900s og uendrede vakter.

Kilde-/JSON-audit H4_DATA_TEMPORAL_SEMANTICS_AUDIT_20261205_001.json,
SHA5a85e3315e7e079f49adcfe925e68a17646205f8337002c7d073951f76db93a1,
fant ingen målt tidskoblings-/label-/modnings-/normaliseringsfeil. Bevar labels.
48fase-/27ukeslettingskontroller var allerede gjennomført og er gjenbrukt.
Neste: ny eksaktplan, faktisk cappedCLI-preflight og fysiskSOURCE før én
frossen dependency-kjøring. Ingen brukt plan relanseres.

Hvis faktiskdiagnose støtter det: én forhåndsvalgt horisontskalertL2-kandidat,
C_new=C_old*tick_ns/horizon_ns=1/48, utenCONTROL-basertC-valg. Dette er en
falsifiserbar hypotese, IKKE målt effektiv utvalgsstørrelse eller optimalC.
Ny kontrakt/INITIAL/nødvendig mekanikk/mainfit må kvalifiseres separat før
trening. Alle genuinefeatures/TF, tidligFIT-prefixstatistikk og senereCONTROL
beholdes. Kandidat som bare bedrerC1 men fortsatt taper motprior beviser ikkeedge.

Den tidligere frosne bidragsdiagnosen nedenfor er fullført og bevart;
prosjektets varige edge-/handelsmål er fortsatt UOPPNÅDD. TEST er forseglet.

## Målt mekanisme og årsaksgrense

Diagnosen gjelder den frosne LINEÆRE H4-referansen, ikke attribusjon av den native
Transformer. Samme tidlig2021 FIT / senere2021 CONTROL,34926/35653issues,
29774/30418kjente og15186/15943kjenteUP/DOWN. UNKNOWN5152/5235beholdes.
Egen kausal FIT-prefix-normalisering, prior, masker, alle6264kolonner,
49kanoniske familie/overflategrupper, alleåttefamilier/femTF, to ulikeM5historier,
75kontekstaliaser, kategorier/static ogfireegneXAU-D1felt er beholdt.

Frosne bidrag som utlignet hverandre påFIT gir mindre utligning eller forsterkning
påCONTROL. Dette forklarer aritmetisk mer ekstreme logits; det beviser ikke
hvorfor bidragenes felles fordeling endret seg. Alle issues brukes i tabellen:

| All-issue variansledd | Event FIT | Event CONTROL | Side FIT | Side CONTROL |
|---|---:|---:|---:|---:|
| Sum av49gruppevarianser |108,51249|106,32901|369,31547|351,40886|
| Netto2×sum krysskovarians |−103,46652|−65,07777|−261,65129|149,01207|
| Samlet logitvarians |5,04597|41,25124|107,66418|500,42093|
| Sum individuelle vektede kolonnevarianser |163,99524|158,75399|296,88971|288,20228|

Identitet: Var(z)=sumVar(g)+2sumCov(g_i,g_j), interceptvar=0. Netto kryssleddet er
AVLEDET fra samlede/gruppemomenter; full parvis kovariansmatrise er ikke lagret.
Samlet marginal varians synker på både kolonne- og gruppenivå. Det er dermed
ikke dokumentert en generell marginal forsterkning av inputvarians. Logits var
allerede store påFIT: sideRMS10,377→22,391; eventRMS2,268→6,592. Intercept er
uendret og lite: event0,080517/side0,046939.

Samtidig forsvinner koblingen til fasit. Dette er F64-LOGIT mot binær fasit,
IKKE tidligere sannsynlighetskovarians/Brier-ledd, og bruker egne kjente masker:

| Kobling | FIT | CONTROL | Kjent n FIT/CONTROL |
|---|---:|---:|---:|
| Event-logit/utfall-kovarians |0,480897|−0,017916|29774/30418|
| Side-logit/UP-kovarians |4,309748|−0,142700|15186/15943|

SMC/liquidity har størst netto tap i summerte sidebidrags fasitkobling:
1,594848→−0,155922. Eksempler: H4-SMC0,526808→−0,040040,
D1-SMC0,384648→−0,048083 ogH1-SMC0,354530→−0,013923. Ingen familie er valgt
bort eller erklært unyttig. Alle grupper/familier/overflater og alle12UTC-måneder
står i rapportene. Gruppert RMS/absoluttbidrag er ikke additive andeler;
variansallokeringer kan være negative.

Dette lokaliserer tapt temporal stabilitet i den frosne lineære funksjonen.
Memorering, regimeskifte, feil regularisering, featurefeil og kausal featureutility
er fortsatt ubevist. OverlappendeH4utfall og gjenbrukt2021CONTROL er avhengig
utvikling, ikke uavhengigTEST, ekte hendelser/ledetid eller handelsøkonomi.
NativeTransformer, andre horisonters årsak, stabil edge og økonomi er ikke
undersøkt av denne attribusjonen.

## Gjennomføring og verifikasjon

H4_FROZEN_CONTRIBUTION_20261205_001 er CLOSED_CONSUMED_COMPLETE, exit0,
686,264s (11min26s), peakRSS3828112KiB (ca3,65GiB). Eksisterende
producer12G/512M/900s, CPU0–7, tråd1, pids64, prosjektlås og cgroupvakter bestod.
Ingen runner-/vaktendring. Én delt provider og én fullF64matrise om gangen.
Matrixarbeid304,143sFIT/311,926sCONTROL; rapport/publisering26,133/26,568s.
Dette er målt omfang, ingen ETA eller vedtak om svakere ressursvakter.

Begge primitiveF32logitkolonner er bitidentiske med originale SCI002 på alle70579
rader, med originale issue/source-akser og validmasker. Kanonisk helmatrise-F64→F32
beholdes. Største bidragsrekonstruksjonsrest7,11e−14; operasjonstellerbaserteF64-
grenser bestod. Grupperegnestykker erstatter aldri publiserte primitive logits.
Faktisk sjuNPZstier, åtteåpninger,78arraydekodinger,736viewbatcher/70579rader.
Parentens28logiske truthfelt pluss tosource_rows er30fysiske dekodinger.
Alle ni zero_work-tellere er0: fit, optimizer, NN, normalisering, targetstatistikk,
featurebuild, statewrite, checkpointlast ogTEST. Én frossen lineærNPZstate er lest;
det er ikke et NN-checkpoint eller en ny fit. Kilde/input/policybookends bestod,
payloaddenials0. Originale logger/claim/terminal/admitted-policy er bevart.

60fokuserte tilfeller bestod:15ren beregning/paritet og45worker/gate/bridge/F64-
batchtilfeller. Tidligere14lineagetester er gjenbrukt, ikke gjentatt.
Syntaks/stalepath/diffcheck og faktisk CLI-preflight bestod. Repoets obligatoriske
kontraktkontroll bestod ved kildecommit `d2c072cd7`. Alle22gamle funksjoner og hele
pure-prefikset er byteidentiske; gamle worker-/prediktor-/datafunksjoner bevares
med eksakt kildeprojeksjon for den nye metadata-/dispatch-ruten.

SOURCE5506745B ogFINAL7000230B er fysisk verifisert på separatMac med F_FULLFSYNC
og uavhengig medlemsreadback. Uavhengig leser kontrollerte41JSON/SHA-bindinger,
234kildefiler, originalparentSOURCE/FINAL, nyeSOURCE269/FINAL18medlemmer,
38988momentdicts og56kovarians-/variansidentiteter i28kohorter. Maksimal
uavhengig summeringsrest3,98e−13 lå innen opprinnelige grenser. Revieweren åpnet
ikke råarkiver; fysisk arkivkontroll og faktisk prognosereplay er roots bevis.
Porten står1claim/1complete/0remaining; prosessen er avsluttet.

## Aktuelle bevis og neste grense

Maskinlesbar eier: `current_work.direction_low_adverse_work.next_H4_frozen_contribution`.
WSL: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Mac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.

- `H4_CONTRIBUTION_SCIENTIFIC_REVIEW_20261205_001.json`, SHA
  `e7d6d77d059bf436eb61e19c279dfe320995c6e5fb18ba18f8db08c224cf8dfb`.
- `H4_CONTRIBUTION_INDEPENDENT_CHECK_20261205_001.json`, SHA
  `3754292b7af09e493c652f6f5721d70fbe50c092874665bad55b9ded050a028a`.
- `H4_FROZEN_CONTRIBUTION_20261205_001/RESULT.json`, SHA
  `743361fea67b6d8f55dbc0deaa85a683a1535118a9084ef421abd538b765d759`.
- Samme runmappe har FIT/CONTROL_CONTRIBUTIONS.json og originale kvitteringer.
- `H4_BIDRAGSANALYSE_20261205.png` påMac er aggregert og visuelt kontrollert.

Rapport og uavhengig sjekk er også SHA-kontrollert på separatMac. Tidligere
lineær-/stabilitetsresultater, originalmodeller og33konfigurasjonsfiler er bevart.
Ikke relanser denne eller gamle SCI002-/stabilitetsplaner.

Neste avgrensede KUN-metadata-spørsmål: hvilke faste gruppe-/TF-par og
avhengigheter bærer skiftet fra negativ til positiv netto samvariasjon?
Dagens rapport identifiserer ikke bestemte par. Eventuell ny binærlesing krever
egen eksakt null-fit-design, kilde-/payload-/ressurskvalifikasjon og engangsport.
Ingen ny kjøring er innrømmet. Brukerens forbud mot ny trening og TEST består;
ingen featurekassering, CONTROL-utvalg, kalibrator, nyttC eller modellvalg følger.

Varig M5/MTF/26månedersmål består. Ingen M1/GC/ekstern makro/Entry/Exit/broker/
ordre/live/paper/demo/spending/promotion; H4 er beregningshorisont, ingen fast
holdetid eller tapsgrense. TEST fra juli2026 er forseglet, juni2026 er utviklings-
VAL. All tung jobb gjennom cappedrunner, én om gangen og fryst kilde; stabil
kontroll15–30min, ingen minuttpolling. DATA/RUNS bare via retention-eieren;
ingen sletting. Push tillatt for ferdig kode/docs/interne refs/aggregerte bevis,
aldri rådata/vekter/secrets/forcepush. Git er historikkilden.
