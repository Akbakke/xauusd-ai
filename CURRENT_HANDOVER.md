# CURRENT HANDOVER — GX1, 30.11.2026

Arbeidssted er `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
Les GX1_RULES.md fullt. Start med branch/log og `bash scripts/gx1_handover.sh --check`
til `/tmp`. Les denne siste overleveringen og aktuelle felt i NEXT_RUN_POLICY.json.
Prosess, eksakt plan, CLAIM/PID, RESULT/TERMINAL og register overstyrer prosa.
Root er integrator og eier policy, launch og retention; agenter har avgrenset eierskap.

## Aktuell kampanje og målt læring

Samme kampanje `NATIVE_V3_M5_TECHNICAL_ONLY_30EPOCH_20261129_002` har fullført
**to epoker og 7388 optimizeroppdateringer**. Registerets fase er EPOCH_COMPLETE;
BEST er epoke2, bad_epochs0. M5-sertifisert-side utviklings-VAL middel-BCE:
baseline0.6926576095753939 → epoke1 0.6886108415196351 → epoke2 0.6881483640838206.
Dette er0.651% relativ tapsreduksjon fra baseline, ikke forbedring i prosentpoeng
accuracy. Det viser et lite positivt læringstegn på gjenbrukt utviklings-VAL;
urørt generalisering, nytte av alle fem prognoser og handelsedge er ikke bevist.

Epoke2 var en hel uavbrutt passering: alle354550 lagrede TRAIN-rader2021–2025,
B96/3694 oppdateringer/siste22, deretter hele34934 utviklings-VAL-rader Jan–Jun2026,
B256/137 forwards/siste118. Faktisk NN-tid inkludert hele VAL var6615.359s,
**1t50m15s ved200W**. Preflight/SOURCE/FINAL og annen operatoroverhead kommer utenom.
Én målt epoke er ikke en garanti for maksimumstid i alle senere epoker.
Alle tellere var eksakte, alle seks bookends true, kildefirewall0. Ingen TEST/M1/GC.
Original RESULT/TERMINAL, LAST/BEST og full FINAL på separat Mac er beholdt.

Aktuelt segment er `NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_RESUME_20261129_005`.
Registrert LAST er segmentets `EPOCH002_COMPLETE_CAMPAIGN.json`, SHA
`a04129badce0c64be4e9f4d90ebb6c5ee2b0b68d562092db1fe11546a206e78e`.
FINAL322 medlemmer er fysisk sikret på separat Mac med F_FULLFSYNC og full
uavhengig medlemsreadback. REGISTER/SOURCE/FINAL-refs står i kampanjepolicyen.

Maks30 epoker, early stopping patience3/min_delta0.0001 på sertifisert M5-side
middel-BCE; baseline er BESTepoke0. Samme AdamW/scheduler/RNG/BEST/bad-epochs
videreføres. Ingen fabrikkreset eller vekter fra forlatt kampanje001. Det gjelder
alle lagrede TRAIN-år2021–2025, ikke hele råhistorikken2009 eller komplett kalender.

## Gjort i denne revisjonen

Tre avgrensede agenter har kontrollert aktuell trening/semantikk/recovery,
repo/operatører og full navngitt lagring. Snapshot omfattet2487 repo-filer og717
kilde-/script-/hookstier.2433 filer og701 kildestier var byte-identiske med forrige
reviderte snapshot; endringer og aktive eierskap ble kontrollert særskilt.
Dette er full inventering og avgrenset manuell/dynamisk revisjon, ikke kjøring av
hver historisk funksjon eller semantisk verifikasjon av alle rådata.

Konkret feil: retention-CLI manglet egen kontroll av capped audit og låseancestry.
Seks linjer i `gx1/scripts/cleanup_gx1_evidence_v1.py` bruker eksisterende vakter
før dispatch. Bibliotekets reachability/slette-/FD-vakter er uendret.15 nye CLI-
tester og170 opprinnelige retention-tester bestod ferskt: **185/185,0feil/skip**.
Testfixture isolerer standard dokumentrot med den originale skanneren; eksplisitte
røtter og named-path-rejection beholdes. Modellen/engine/oppskrift ble ikke endret.
Alle160 Q3-kildeeiere er fysisk rehashet identiske. Ny initialbaseline trengs ikke.

En eldre143-tests kvittering viste seg å være OANDA-backfill, ikke retention.
Tidligere143/158-retentionpåstander er trukket tilbake i bevarte corrigenda.
Fersk185-kvittering er autoritativ. En tidlig avbrutt testkjøring er bevart som
avbrutt, ikke PASS. Seks manglende gamle `/tmp`-kvitteringer er byte-eksakt
restaurert fra verifisert tidligere Mac-arkiv. Ingen originaler er omskrevet.
Statusleseren avviste også ekte kampanje-TERMINAL fordi den bare kjente eldre
COLD/MAIN. Eksisterende metadata-witness er utvidet til eksakt forbrukt kampanje
med hashbundet acceptance/RESULT/CLAIM, seks bookends og uendret TEST/HW-kontroll.
31 fokuserte tester bestod (12 nye kampanjetilfeller og19 eksisterende tekniske);
aktuell handover --check bestod mot ekte epoke2. Begge filer er utenfor Q3s160.

SYSTEM_MAP og NATIVE_LEARNING peker nå til aktuell campaign-rute; eldre
full_run/full_train/full_resume er beholdte forgjengere, ikke ny launchautorisasjon.

## Lagring og faktisk opprydding

Navngitte XAU-røtter i WSL brukte365.09GB allokert ved inventering. Separat EURUSD
31.42GB er annen eier og urørt. Hele ext4 brukte440.14GB; forskjellen utenfor
navngitte røtter er ikke påstått ledig eller slettbar.29.39GB tilsynelatende kopier
var eksisterende hardlinks som ikke gir tilsvarende frigjøring ved ett alias.
226966 oppføringer/209060 regulære filer er metadata-inventert uten feil.
Mac-backup har22.93GB stat-allokert;22.48GB relevante fysiske arkiv-/backupbytes
har fått faktisk SHA-readback. Det er ikke en dekoding av alle500GB modell/rådata.

Ny eksakt retention-plan, dry-run, godkjenning og ekte eier-execute fullførte
DELETE_COMPLETE for **én bevist regenerert GCG6-prefixfil**.1,332,080,640 allokerte
bytes ble slettet; målt økning i tilgjengelig filsystemplass var1,332,035,584 bytes
(netto filsystemendring; årsaken til differansen er ikke målt). Originalkilden1,887,929,359bytes er fysisk SHA-
verifisert og beholdt, sammen med produsent/TERMINAL. Target og quarantine er borte.
Vedtak `GX1-USER-CLEANUP-GCG6-20261130-001` er forbrukt/rem0. Ingen håndsletting.
Den midlertidige kvalifiserte per-prosess FD-lesetilgangen er avsluttet; vanlig
UID1000 har igjen CapEff/CapAmb0. Ingen global rettighets- eller vaktendring.

Større D1/V38/GC-MTF-cache og senere gjenbrukt signal.mmap er fortsatt beskyttet
av faktiske referanser/protected leaves eller manglende regenererbarhetsbevis.
De er beholdt; retention-grafen ble ikke svekket for å nå en slettekvote.
Ingen kildefil var bevist frakoblet etter referanse-/import-/test-/eierskapskontroll.
Aktive inputs, råkilder, checkpoints, vekter, originale bevis og TEST er beholdt.
Ingen VHDX-komprimering. Diagnostisk fullinventar er ikke ny sletteautoritet.

Samlet rapport og agent-/slette-/testbevis ligger i
`/home/andre2/GX1_RUNS/GX1_WHOLE_PROJECT_AUDIT_20261130_001`.
Tilsvarende leveranse på separat Mac ligger i
`/Users/andrekildalbakke/GX1_BACKUP/GX1_WHOLE_PROJECT_AUDIT_20261130_001`.
Eksakte rapport-/plan-/godkjennings-/execute-SHAer står i NEXT_RUN_POLICY.

## Recovery, drift og neste steg

Kvalifisert recovery er fanget SIGTERM15, autentisk RESULT/TERMINAL og seks rene
bookends, lukket aksept og fysisk FINAL, deretter ekte Windows/WSL-omstart og kald
full10-tilstandslikhet. **Plutselig PC-lås/hardreset/SIGKILL uten RESULT/TERMINAL
er fortsatt UKVALIFISERT og SPERRET.** Et bevart checkpoint alene er ikke adgang.
Dette er en åpen alvorlig recovery-begrensning, ikke en feil som ble løst her.
Årsaken til tidligere254.11W-spike er fortsatt ukjent.

200W er requested/enforced driver-/keeper-target;250W er uendret nødstopp for
faktisk draw. GPUcore75C/mem80C/VRAM12GiB, CPU80C/125W, hostminne/commit8GiB,
20G/512M,8tråder/CPU0–18/tasks128 og12000/11970s per epoke/rest beholdes.
Ingen automatisk omstart eller vanlig Windows-vedlikehold som oppdiktet treningsstopp.

Ved dette lukkede audit-snapshotet kjører ingen NN, alle seks flagg er false.
Original Mac-supervisor ble holdt etter ekte epoch2/FINAL og pensjonert uten signal
til WSL/treneren. PREPARED plan006 fikk ingen CLAIM og er pensjonert/rem0; aldri
relanser den. Etter sjekket commit/push skal uendret eksisterende Mac-controller
starte fersk sekvens007 fra registrert LAST7388, mot epoke3-slutt11082. Egen ny
preflight, fysisk SOURCE/register og eksakt admisjon må bestå før NN. Bare aktuell
policy/CLAIM/ekte prosess viser livekjøring; denne teksten er et boundary-snapshot.
Ingen kilde/HEAD/policy-endring under fryst NN. Stabil langkjøring kontrolleres
omtrent hver15.–30.minutt; ingen minuttvis modellpolling eller ekstra modellrunder.

Aktiv profil beholder åtte genuine XAU-familier og M5/M15/H1/H4/D1, fire egne
native tekniske D1-felt,261 signal-/75 kontinuerlige kontekst-/1 kategorisk felt.
M5 primær-side-BCE pluss ni hjelpetasker trenes; alle TF er konsumert, ikke bevist
nyttige prognoser.57 eksterne makrofelt/GC er utsatt og M1 er ikke retningsinput.
Juni2026 er gjenbrukt utviklings-VAL; TEST fra juli er forseglet. Historisk20punkts
13PASS/3FAIL/4UNKNOWN og17870 klokkeavvik er ikke ommerket til løst.
Ingen live/paper/broker/ordre/spending/promotion. Ingen fast tapsgrense/holdetid.
