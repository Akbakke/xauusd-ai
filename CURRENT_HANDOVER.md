# CURRENT HANDOVER — GX1, 08.12.2026

## Aktivt mål og status

`M5_FIRST_SIDE_TRUTH_OBJECTIVE_COVERAGE_SOURCE_QUALIFIED`.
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

Aktiv `native_m5_first_side_conditional`, contract44ad4cc2:48 betingede første-UP-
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

## Konkret neste steg og åpne grenser

Scope én avgrenset CPU-kontroll av **eksisterende TRAIN-fasit og maskenes overlapp**:
hvilke kjente aktivitet-/side-/terminal-/prisbanefakta faller utenfor dagens
betingede første-side-supervisjon? Gjenbruk eksisterende definisjoner, akser og inputs;
ingen nye labels, terskler, prognoser eller fit. Kun kildeforberedelse nå under SourceScope3a0ad893; én supplied-arrayfunksjon og
fokuserte syntetiske tester i eksisterende første-side-auditeier. Root eier privat
read-only-wrapper og metadata-backupadapter. Åtte distinkte syntetiske tester er
faktisk bestått på2,163s under4G-cap uten ektepayload/modell/skriveforsøk. Gamle26
auditorfunksjoner og11testdefinisjoner er byteuendret. V3-providerHLC og eksakt
TF-vinduslengde er bevart; D1 kobles ikke til240min.
[Kilde og tester](docs/M5_FIRST_SIDE_TRUTH_OBJECTIVE_COVERAGE_SOURCE_REVIEW_20261208.json).
Ingen ny auditplan/payload/NN/fit/TEST-admisjon. Gjenbruk
`gx1/contracts/market_state_native_m5_targets_v1.py`, eksisterende RAW001 og
[allbar/kildebro](docs/M5_ALL_BAR_TRUTH_ALIGNMENT_REVIEW_20261207.json). Broen var
metadata/AST, ikke fersk arrayreplay. Relevante metodeseksjoner er i
[docs/NATIVE_LEARNING.md](docs/NATIVE_LEARNING.md): Retning med liten motbevegelse,
Prognosemål før Entry og Issue-relativ native M5-prisbane.

Conditional first-side er en deloppgave, ikke aktivitet/FLAT, vedvarende retning
eller prognose for liten preMFE-MAE. Alle tillatte issueakser er bevart, men dette
beviser ikke komplett observerbar handelsfasit på alle bars. Rå prisfortegn,
første-treff og vedvarende markedsretning er ulike sannheter. Det strukturelle
målgapet er påvist; at det alene forklarer de negative resultatene er ubevist.
Nyttig feature-/TF-samvirke, senere prognoseverdi, selektivitet og økonomi er fortsatt
ubevist. Ingen enkelt fullstendig årsak er etablert. Teknisk PASS og TRAIN-fit
avslutter ikke hovedmålet. Beregningshorisont er ingen maksimal holdetid/tapsgrense.
TEST scores bare etter forward-journalen i GX1_RULES; alle åpne posisjoner og valgte
handler må med i eventuell senere økonomi.
