# CURRENT HANDOVER — GX1, 08.12.2026

## Aktivt mål og status

`M5_JOINT_STATE_PATH_TRAIN_STATISTICS_QUALIFIED_FACTORY_INITIAL_PREPARATION`.
Hovedmålet er aktivt og ikke oppnådd: kausale M5-prognoser som støtter LONG i
oppgang, SHORT i nedgang og avståelse ved FLAT, med liten preMFE-MAE. Åtte genuine
tekniske familier og M15/H1/H4/D1 skal støtte M5; D1-kontekst beholdes. Det varige
MTF/26måneders-MBP-målet følger GX1_RULES.md. M1 er stengt. GC/MBP/eksternmakro er
utsatt innen aktiv ren TA-profil, ikke permanent fjernet fra prosjektmålet.

NEXT_RUN_POLICY er eneste statuseier under `current_work.direction_low_adverse_work`.
Goal-thread: `01a25206-3249-7293-8631-98f004d96d84`. Ingen aktiv eller klargjort jobb;
alle seks globale treningsporter er false. Alle nedenfor nevnte engangsjobber er
fullført, kvalifisert og konsumert; ingen relanseres. TEST er forseglet, juni er
**gjenbrukt utviklings-VAL**. Ingen live/paper/broker/ordre/spending/promotion.

Arbeid bare `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`; Mac er lagring.
Start med branch/log5, GX1_RULES.md og `bash scripts/gx1_handover.sh --check`.
Bevar33private untracked OOF-planer. Prosess/terminal overstyrer prosa; observasjons-
gater er aldri launchadmisjon. Én capped tung CURRENT-jobb. Fysisk PC-omstart ved
verifisert tomgang før HVER optimizerjobb, også WARM/COLD; DATA/INITIAL/eval uten
updates er ikke trening. Stabil tung jobb kontrolleres normalt hvert15.–30.minutt.

E: `/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Mac: `/Users/andrekildalbakke/GX1_BACKUP/GX1_DIRECTION_LOW_ADVERSE_20261203_001`.
Ingen DATA/RUNS-sletting uten retention-eier. Historikk og originale feilkvitteringer
bevares i Git og originale evidensområder; ikke nye historikkmapper.

## Gjort og målt

Fullført `native_m5_first_side_conditional`, contract44ad4cc2:48 betingede første-UP-
logits5–240min, maskert BCE på alle identifiserbare førsteutfall, også senere-BOTH.
Samme åtte familier/fem TF/norm/seed/AdamW. TRAIN354550issues2021–2025,15612859kjente
issue-horisontceller;1405541ukjente/no-hit/ordreuløste celler beholdes med masker.
En issue og48horisonter er ikke48uavhengige observasjoner. Ukjent er aldri FLAT.

Egen DATA, INITIAL3694forwards/0updates, WARM og COLD/full10/outside-replay er
kvalifisert. Gradientkontakt ved alle36trainablerøtter beviser ikke nytte per
feature/familie/TF. Opprinnelig kronologisk SCI3694updates/7388forwards ga TRAIN-NLL
0,692759414 mot INITIAL0,693146775; AUC0,513890–0,518331. Års-/kvartalsaudit viser
NLL/Brier bedre INITIAL i2021–24 alle48H, men verre i2025 alle48H.17/20kvartaler
bedre;2025Q1/Q2/Q3 verre. Dette er egen TRAIN, ikke årsaks- eller generaliseringsbevis.
[Egen DATA](docs/M5_FIRST_SIDE_CONDITIONAL_DATA_REVIEW_20261208.json),
[INITIAL](docs/M5_FIRST_SIDE_CONDITIONAL_INITIAL_REVIEW_20261208.json),
[WARM](docs/M5_FIRST_SIDE_CONDITIONAL_WARM_REVIEW_20261208.json),
[COLD](docs/M5_FIRST_SIDE_CONDITIONAL_COLD_REVIEW_20261208.json),
[SCI](docs/M5_FIRST_SIDE_CONDITIONAL_SCI_REVIEW_20261208.json),
[års-/kvartalskontroll](docs/M5_FIRST_SIDE_CONDITIONAL_TRAIN_YEAR_REVIEW_20261208.json).

Egen fryst June003:6024issues/48H,267100kjente førsteceller og22052ukjente;63forwards,
0updates/refit. NLL0,693536100/Brier0,250194137 verre INITIAL0,693172037/0,250012428
alle48H. AUC0,507098–0,512032. Forhåndsvalgte fire kohorter/26UTCdager/fem mandagsuker
er avlest fra lagret output. Senere-BOTH har delgevinst, samlet properforbedring
feiler. [Opprinnelig juni-kontroll](docs/M5_FIRST_SIDE_CONDITIONAL_DEV_JUNE_REVIEW_20261208.json).

Én forbedringshypotese er deretter fullført: kun rekkefølgen av hele B96-batcher
endret med fast privatRandom20260911. Batch0 først/tail3693 sist; alle3694 besøkt
én gang, vektorSHAd67a3871/identitet03b51ebe. Freshfactory/egenINITIAL, samme modell,
fasit/tap/features/TF/norm/seed/3694updates. Ingen ekstra epoch, kalibrator, seed,
permutasjon eller checkpoint-utvalg. Scope37f43f08 krever én full TRAIN+juni-
sammenligning og stopp etterpå. Fysisk PC-omstartboot12→13 er verifisert førSCI.

NySCI `M5_FIRST_SIDE_CONDITIONAL_SCI_20261208_001`, ec408a6e/8c6a4e7b, er faktisk
fullført5659,020s/exit0.3694updates/7388forwards,15egne checkpoints, full10/prefikser/
kilde296/input/policy består. SOURCE413 a44ecf43/af41a8cd og FINAL36 f89d364e/8a967067
har separatMac F_FULLFSYNC/SHA/uavhengig memberreadback. Begge originale SCI-er og
alle originale checkpoints bevares. [SCI-bevis](docs/M5_FIRST_SIDE_CONDITIONAL_BATCH_ORDER_SCI_REVIEW_20261208.json).

**Hele den forhåndsvalgte rekkefølgekandidaten forkastes:**

- TRAIN-bias P−Y øker fra+0,006480317 til+0,010367919.2025NLL0,693431806/Brier
  0,250142131 er verre både INITIAL og kronologisk. Bare2/5år og10/20kvartaler har
  bedre proper enn kronologisk. PooledAUC bedres48/48, men2024/2025AUC svekkes48/48.
- June004 NLL0,694194985/Brier0,250521810 er verre både INITIAL og kronologisk
  alle48H. AUC0,509702–0,512893 bedres48/48 mot kronologisk; det oppveier ikke feilen.
- Senere-BOTH167300celler: NLL0,692954009/Brier0,249902949 verre kronologisk
  0,692610338/0,249731740. NLL/Brier verre ogAUC lavere47/47definerteH; tomH5 er null.
- Samlet juni-proper bedres bare10/26dager og1/5uker mot kronologisk. Alle128grupper,
  all48H, tellinger, fasit/kalender, faste referanser og null-AUC-er er kontrollert;
  ingen bestegruppe velges som kausalt handelsfilter.

[Samlet beslutning og kohorttall](docs/M5_FIRST_SIDE_CONDITIONAL_BATCH_ORDER_COMPARISON_REVIEW_20261208.json),
[alle TRAIN-år/kvartaler](docs/M5_FIRST_SIDE_CONDITIONAL_BATCH_ORDER_TRAIN_YEAR_REVIEW_20261208.json),
[fryst juni](docs/M5_FIRST_SIDE_CONDITIONAL_BATCH_ORDER_DEV_JUNE_REVIEW_20261208.json).

Års00240,705s og SavedSTRATA0037,389s var capped4G CPU, hver2NPZ/13arrays/6opens,
0NN/fit/optimizer. ÅrsSOURCE43/FINAL14 er fysisk verifisert. June00465,031s utførte
63forwards/14opens/7outputs/0updates; SOURCE400/FINAL9 er fysisk verifisert. Siste
SavedSTRATA003 resultat78f3388e/receiptddca2250/terminalbdc534a1 har uavhengig parvis
JSONreviewa62ee5a6. MetadataSOURCE33 og FINAL13 er fysisk F_FULLFSYNC/SHA/uavhengig
memberreadback-verifisert; FINAL9c84a63a/840a9a33. InputNPZ/PT kopieres ikke på nytt.
Alle jobber er lukket1/1/0. Ingen flere NN/fit/varianter i dette forsøket.

Kildetester og numeriske eiere gjenbrukes: batch-order282distinkte testnoder
kvalifisert (287rapporterte XMLutfall inkluderer fem ekstra summaryutfall), June50
noder (127rapporterte inkluderer77summaryutfall). Originale feil og målrettede
rettelser er bevart. Ingen nye fullsuiter nødvendig for denne JSON/docs-integrasjonen.
Modell15cb95ee/targets2aef7846/capped91425693 og fysiske kjerner14cec/440a/45da er urørt.
Private adapterendringer gjelder målte metadata-/importrekkefølge-/namespacefeil,
ikke numerikk, ONLINE-funksjon eller vakter. [Ordenskilde](docs/M5_FIRST_SIDE_CONDITIONAL_BATCH_ORDER_SOURCE_REVIEW_20261208.json)
og [juni-kilde](docs/M5_FIRST_SIDE_CONDITIONAL_BATCH_ORDER_DEV_JUNE_SOURCE_REVIEW_20261208.json).

## Ny måling: faktisk TRAIN-fasit mot det trente første-side-målet

`M5_FIRST_SIDE_TRUTH_OBJECTIVE_COVERAGE_20261208_001` er fullført, uavhengig
kontrollert og fysisk bevart; konsumert1/1/0. Én capped4G/512M/1tråd CPUavlesning
på26,918s/exit0: tre eksisterendeTRAIN-NPZ,29sertifiserte arrays,9opens/6SHA,
0modellimport/NN/fit/optimizer/skriveforsøk. Alle354550issues2021–2025,48H og femTF
beholdt. Eksaktefirst-UP33836cd9/knownc548345d matcher maskene som faktisk trente.
630faktapakker/30TFpaneler og alleårsummer er kontrollert punktvis motpooled;
unikeTF-targetbarer og min/max-forsinkelser summeres ikke som uavhengige utfall.

Målt mål-/supervisjonsgap, ikke en ny rådatafeil:

| Tidsramme | Kjente lokale FLAT-issues | Kjent konservativ side | Kjent hel issue-prisbane |
| --- | ---: | ---: | ---: |
| M5 | 35 847 | 228 951 | 353 230 |
| M15 | 51 542 | 209 939 | 351 107 |
| H1 | 60 757 | 193 317 | 341 589 |
| H4 | 53 830 | 202 161 | 303 767 |
| D1 | 17 617 | 238 858 | 67 930 |

Dagens betingede første-side-output/BCE har ingen FLAT- eller preMFE-MAE-prognose.
VedH5 faller34987av35847kjenteM5-FLAT-issues utenforfirst-side-masken (97,6009%).
SammeH5 har117008kjente terminal-/prisbanerader utenfor denne masken. VedH240 er
33553av dekjente lokaleM5-FLAT-issues med i første-side-supervisjonen: spørsmålene
har ulike vinduer/ankre og dette er ikke selvmotsigende labels eller målte feil.
Alle48viser15612859kjente førsteceller;1405541utelates:156520kjent-nohit,
1136518sammebar-ordreUNKNOWN og112503annenUNKNOWN. Ingen av disse blir gjettet FLAT.

V3-providerHLC beholdes: kjent side krever kjentACTIVE+autentisert HLC, ikke alltid
komplettM5-bane. Restituerte HLC-fakta uten komplettM5-vindu er124M15/716H1/51296H4/
289964D1-issues. NativeTF-vindu kan starte etterissue; rå issue-prisbane er separat.
D1/1440 har ingen matchet første-side-head innen240min. Terminal kan være kjent over
et gap mens prisbane er ukjent, og omvendt; signert negativ/nullMFE og0≤preMAE-L≤U
beholdes. Dette er sertifisert-arrayavlesning, ikke ny råOHLC-/ATR-/kalenderreplay.
[Fullt målegrunnlag, alleår/TF/48H og grenser](docs/M5_FIRST_SIDE_TRUTH_OBJECTIVE_COVERAGE_REVIEW_20261208.json).

Resultat250b8aba/receipt0fe2462a/terminal6a4c4d9b og uavhengig JSONreviewec4aa49a.
MetadataSOURCE38 56641f9e/286eee16 og FINAL14 29080e4d/5caf9ca8 har separatMac
F_FULLFSYNC/SHA/uavhengigmemberreadback. Tre eksakteinput-NPZ har gjenbrukte
originale fysiske medlemsbevis; ingen inputkopiering. HLC sitt historiskeMac-
manifest/schema er bevart. Åtte faktiske distinkte syntetiske tester på2,163s og
11små nye policyguardcases består. Gamle26auditorfunksjoner og11testdefinisjoner
er byteuendret. Teststarterens egne parse-/sys.path-feil er bevart/omtalt; de
skjedde førtester/payload og er ikke produksjons- eller treningsfeil.
[Kilde-/testbevis](docs/M5_FIRST_SIDE_TRUTH_OBJECTIVE_COVERAGE_SOURCE_REVIEW_20261208.json).

## Neste konkrete steg og ubeviste grenser

Samlet native tilstands-/prisbanekandidat er designet i eksisterende modell-/tapseiere.
Gjenbruk alle genuine familier, femTF, full nativebackbone og eksisterende kjente
aktivitet/FLAT-/side-/MFE-/preMFE-MAE-mål med sanne separate masker. Bind eksakte
outputs, proper tap/denominatorer og fast senere evaluering før implementasjon/fit.
Ingen gjettet terskel, nyttevekt, klassekvote eller utvalg av bestehorisont. Ny
ONLINE-funksjon krever fersk samlet INITIAL og ekte WARM/COLD; fysisk PC-omstart
før hver optimizerjobb. 50-output-kjernen er implementert i seks eksisterende eiere under SourceScope146d8182.
Alle gamle filbytes er eksakte prefikser. Egen certifiability-prognose skiller
kjent ACTIVE_AMBIG fra FLAT og manglende HLC. Samlet72distinkte syntetiske CPU-noder
er kvalifisert via64+7+1; ingen fersk72-PASS-fullsuite påstås. Begge negative runder
og eksakt fixture-delta er bevart. Nye metadata-/head-aksegap er lukket før kvalifisering.
[Kjerne-/testbevis og presise begrensninger](docs/M5_JOINT_NATIVE_STATE_PATH_CORE_SOURCE_REVIEW_20261208.json).
Ekte TRAIN-projeksjon og35RMS/F32-statistikk er nå kvalifisert, se nedenfor.
Egen19-array target-NPZ, inputnormalisering/fullnativefactory, CUDA og egen
INITIAL/WARM/COLD/SCI er fortsatt ukvalifisert. Neste er bare minste egen
DATA-materialisering/fullnativefactory og null-updateINITIAL i eksisterende
eiere/vakter. Ingen ny payload-/GPU-/optimizer-/fitplan er innrømmet nå.

Rå prisfortegn, første-treff, lokal TF-tilstand og vedvarende markedsretning er
ulike sannheter. Det strukturelle målgapet er målt; at det alene forklarer svak
læring er ubevist. Nyttig feature-/TF-samvirke, senere prognoseverdi, selektivitet,
liten motbevegelse og økonomi gjenstår. Teknisk PASS/TRAIN-fit avslutter ikke målet.
Beregningshorisont er ingen holdetids-/tapsgrense. TEST følger bare forwardjournalen
i GX1_RULES; ingen ny TEST-adgang, live/paper/broker/ordre/spending/promotion.
Metode: [NATIVE_LEARNING](docs/NATIVE_LEARNING.md), relevante seksjoner om retning
med liten motbevegelse, prognosemål før Entry og issue-relativ nativeM5-prisbane.

## Ekte TRAIN-statistikk for samlet tilstand/prisbane

`M5_JOINT_STATE_PATH_TRAIN_STATS_20261208_001` fullført13,798s/exit0, konsumert1/1/0.
Alle354550issues2021–2025: to sertifiserteHLC/RAW-NPZ,25arrays,6opens/4SHA.
Canonical joint-projeksjon/prior/certificate/statistikk/require-model-data kjørt én
gang;0modellbygg/NN/optimizer/CUDA/backward/payloadmodeller/prosjektskriving.
Modellklasseimports er eksplisitt tillatt av401d29bd etter målt importavhengighet;
bygg/forward/optimizer/CUDA er hardblokket før canonicalimport. Ingen kildeendring
i numeriske eiere. Eksaktmetadata-preflight4,432s og18små guardcases består;
for stor -c-argumentstart feilet før cap/child/payload og er bevart i guardreceipt.

Alle35RMS er endelige/positive:0,041477211–0,783510089. Alle20F32preMAE-midler og
10F32L/U-gap er positive; minstegap0,003756091. Masker/klasse-/årssummer lukker:
10158615kjente kontinuerlige celler +1772410kjenteACT =frossenM11931025.
Alle3694B96-batcher har støtte, tail22; dette er ikke uavhengige observasjoner.
KjenteD1-prisbaner67930/354550, terminal281482; UNKNOWN beholdes. Ingen nye terskler,
labels eller gjettet FLAT. Dette kvalifiserer targetstatistikk, ikke NNfactory,
likegod gradientkondisjonering, læring eller senere prognoseverdi.

Resultat67891d44/receipt4d15f5db/terminalae1235c3; uavhengig JSONreviewdb238950
rekonstruerer F32scale/bias/decode/gap eksakt og kontrollerer alleår/batcher/masker.
SOURCE44fb567012/a64e0dca og FINAL15cbcc6cfd/d3a3c9ee har separatMac
F_FULLFSYNC/SHA/uavhengigmemberreadback. Gamleinput-NPZ kopieres ikke på nytt.
[Samlet statistikkbevis og grenser](docs/M5_JOINT_STATE_PATH_TRAIN_STATISTICS_REVIEW_20261208.json).

Egen DATA/INITIAL-dispatch er kilde-/syntetisk kvalifisert under
M5_JOINT_STATE_PATH_DATA_INITIAL_SOURCE_20261208_001, Scope41800470. Fem eksisterende
kode-/testeiere; ingen numerisk kjerneendring, refit eller treningsrolle åpnet.
DATA har egen19-array NPZ med sanneNaN/masker og byteeksakt gjenbruk av678-metadata;
INITIAL har freshjoint50/fullnative/sammeprovider og3694forwards/0updates.

Fokus00115,075s:63distinkte,62PASS/1fixtureFAIL; original8e8be382 bevart. To null-
arbeidstellere, NaN-readback og ekteknown_count-ABI er lukket med minste rettelser.
Fokus0023,554s fcb1316c:4/4PASS (to berørtefixtures, ektecanonical scorer, historiskAST).
Samlet65distinktePASS=61uendrede+4; ingen fersk65suite påstås. Ingen genuinepayload/
prosjektskriving/CUDA i testene. Uavhengig source-review58c318f1 består.

Ekte normalisering/binding d948/99f7 og678task/cert/stats lukker jointmetadatakontrakt
81dd1874 på4,010s/exit0; receipt2115b622.0payload/NN/optimizer/CUDA/refit, alle bokender.
Dette er ikke lesing avfeaturematriser eller genuinefullnativefactory. Backupadapter
D973 (ScopeAddendum52258670) beholder frosne14cec/440a/45da og eksakt own generated-map.
[Dispatchekilde, tester og grenser](docs/M5_JOINT_STATE_PATH_DATA_INITIAL_SOURCE_REVIEW_20261208.json).
Neste er egenDATA-plan/Q/metadatapreflight/SOURCE før én innrømmet19-array materialisering,
deretter egenDATA-FINAL og nyguardedINITIAL. Ingen genuinjobb eller optimizeradmisjon nå.
