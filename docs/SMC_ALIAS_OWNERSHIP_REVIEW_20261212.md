# Eierskap for seks lokale M5-/MTF-aliaser

Gjennomgått 12.12.2026 i `/home/andre2/src/GX1_CURRENT`, branch
`work/gx1-current`. Arbeidsstatus eies av `NEXT_RUN_POLICY.json` og siste
`CURRENT_HANDOVER.md`. Dette dokumentet avklarer eksisterende eierskap og en
mulig senere harmonisering; ingen ruting-, modell-, provider- eller tapsendring
er anvendt, og ingen treningsautoritet følger av gjennomgangen.

## Målt eksisterende ruting

Den aktive tekniske profilkompilatoren ble eksekvert under sensorrevisjonen.
Profilen er `entry_only_native_xau_technical_mtf_v1`, SHA256
`a0fdaf47276ff11e2732dbbcf5bdc8e3f180f7a6cea06714464fb787a8f5b73a`.
Den uendrede klassifikasjonseierens fil-SHA256 er
`05dba4312ea1bc58f04c85488f273254cb1658de7305a08323b7bd578b33306d`,
bekreftet igjen før denne dokumentasjonen på HEAD `905b8500e`.

Aliasene nedenfor kommer fra den eksekverbare eieren
[`model_native_m5_local_per_bar_exact_aliases`](../gx1/features/entry_model_native_feature_layers_v1.py)
(linje 411–465, særlig 440–446). De beskriver samme M5-formler på to inputflater;
MTF-kolonnen brukes også på de øvrige tidsrammene. Hele den deklarerte
same-M5-aliaslisten har 187 par; nøyaktig disse seks har ulik familieeier:

| Lokalt signalnavn | MTF-navn | Lokal familie | MTF-familie |
|---|---|---|---|
| `smc_bos_up` | `mtf_smc_bos_up` | `structure_swing_encoder` | `smc_liquidity_encoder` |
| `smc_bos_down` | `mtf_smc_bos_down` | `structure_swing_encoder` | `smc_liquidity_encoder` |
| `smc_choch_up` | `mtf_smc_choch_up` | `structure_swing_encoder` | `smc_liquidity_encoder` |
| `smc_choch_down` | `mtf_smc_choch_down` | `structure_swing_encoder` | `smc_liquidity_encoder` |
| `smc_bos_displacement_atr` | `mtf_smc_bos_displacement_atr` | `structure_swing_encoder` | `smc_liquidity_encoder` |
| `smc_swing_state` | `mtf_smc_swing_state` | `structure_swing_encoder` | `smc_liquidity_encoder` |

Verdiene finnes fortsatt på begge flater. Gjennomgangen fant ingen fjernet
feature eller manglende TF som følge av denne forskjellen. Lokale og MTF-vinduer
har egne historikklengder og lærte projeksjoner; formelidentitet alene gjør dem
ikke til uavhengige signaler eller beviser samme lærte virkning.

## Hva kontraktene faktisk krever

[`entry_specialist_feature_groups_v1.py`](../gx1/features/entry_specialist_feature_groups_v1.py)
krever en uttømmende, ikke-overlappende familiepartisjon og åtte ikke-tomme
familier på hver flate (246–284, 1813–1827 og 1891–1901). Dagens ruting består
disse kontrollene. Hvert av de seks feltene har én eier på hver flate.

Regel 19s kontekstalias- og statistikkeierskap konkretiseres av
`model_native_context_temporal_alias_policy` i samme fil (1302–1364).
Denne policyen utleder signalnavn med `ctx_cont.`-prefiks som overlapper det
ordnede kontekstregisteret, med signalet som eier av kopierte statistikker.
De seks feltene i tabellen inngår ikke i denne temporal-/kontekstaliaslisten.
Same-M5-/per-bar-aliasfunksjonen binder formelidentitet og krever eget
verdibevis; den inneholder ingen direkte kontroll av lik familie på to flater.
Et brudd på den eksekverbare kontekstalias-/normaliseringskontrakten er derfor
ikke demonstrert av denne forskjellen.

Samtidig sier MTF-rutingens erklæring (112–116) at flatene bruker de samme åtte
semantiske eierne. Familieavtalene (52–62) beskriver `structure_swing_encoder`
med HH/HL/LH/LL, BOS/CHoCH og swingstruktur; `smc_liquidity_encoder` beskrives
med sweep/reclaim, false breakout, S/R, nivåer og premium/discount.
Dette gir et konkret semantisk avvik å avklare, selv om partisjonskontrollene
ikke feiler.

## Kilden støtter å beholde lokal structure-eier

Den uttrykkelige lokale familieavtalen i `entry_specialist_feature_groups_v1.py`
(698–721) legger BOS-displacement og de sidede CHoCH-flaggene på structure-siden,
mens sweep-feltene beholdes på liquidity-siden. Importguarden (1438–1458)
kontrollerer denne fordelingen. En ren lokal seksfelts-overstyring til SMC ble
prøvd som kilde kompilert i minnet og avvist: `smc_local_event_layer` ville få
SMC=20 mot kontraktens structure=3/SMC=17.

Den uavhengige rutingledgeren i
[`tests/test_entry_specialist_feature_groups.py`](../tests/test_entry_specialist_feature_groups.py)
(696–747) plasserer alle seks lokale navn i `structure_swing_encoder`.
Ledgeren er et endringsvarsel, ikke alene et korrekthetsbevis. Produsentens
formler støtter samme tolkning: bekreftet swingtilstand, BOS/CHoCH og
BOS-displacement, se [`smc_v1.py`](../gx1/features/smc_v1.py)
(9–12, 987–998 og 1032–1057).

Det er dermed ingen kildebasert grunn til å foretrekke at de lokale feltene
flyttes til SMC. Den minste semantisk begrunnede kandidaten er å beholde dagens
lokale eiere og flytte bare de seks MTF-navnene fra liquidity til structure.
Dette er en designkandidat; forbedret prisrangering eller handelsedge er ikke målt.

## Avgrenset senere harmonisering og identitet

En foreslått patch ble kompilert i minnet, uten å endre CURRENT. Den tar en
navngitt seksfeltsmengde inn i eksisterende MTF-structure-gruppe og ut av
MTF-liquidity-gruppen. Profilpayloadens eneste endring var
`mtf_indices_by_specialist`, med følgende tellinger:

| Flate / familie | Nå | Kandidat |
|---|---:|---:|
| Hver TF: structure | 24 | 30 |
| Hver TF: liquidity | 76 | 70 |
| Lokalt: structure / liquidity | 30 / 69 | 30 / 69 |
| Kontekst: structure / liquidity | 6 / 14 | 6 / 14 |

Andre familietellinger og feltbredder var uendret. Alle åtte familier,
M5/M15/H1/H4/D1 og samtlige genuine felter bevares: 261 lokale signaler,
75 kontinuerlige kontekstfelt, ett kategorisk felt og 256 felt per TF.
Kandidatens beregnede tekniske profilhash var
`91d17a6460b8cb0c8ad53ca3ab80e8bdc4a446b475fbfb6991a4590b77ae6817`.
Den er ingen kvalifisert ny input-/modellidentitet eller kjøreautoritet.

Ved eventuell senere anvendelse må den uavhengige seksfeltsavgjørelsen også
inn i den eksisterende rutingtesten
[`test_v4_routes_every_field_to_all_eight_specialists`](../tests/test_htf_v4_per_bar_contract.py)
(471–534). Testen forventer nå hele det SMC-produserte MTF-settet i liquidity.
Sjekk de seks konkrete navnene mot begge flater og behold sweep-/nivåfeltene
hos deres eksisterende eiere; ikke oppdater forventninger blindt fra ny kode.

Original SCI-diagnose må først bruke original funksjon, kilde, profil,
normalisering og checkpoints. En harmonisering endrer faktisk MTF-indeksutvalg
og gate-/projeksjonsbredder. Gamle checkpoints, planer, SOURCE-kvitteringer,
inputbindinger og INITIAL skal bevares med sine opprinnelige identiteter.
De ommerkes ikke til den nye funksjonen.

En anvendt kandidat krever egen profil-/provider-/normaliserings-/inputbinding-/
modellidentitet. Uendrede råarrays, fitpopulasjoner eller numeriske statistikker
kan bare gjenbrukes etter eksplisitt identitets- og verdiavstemming. Ny funksjon
krever egen INITIAL og nødvendig gradient-/WARM/COLD-kvalifisering før en ny,
eksakt innrømmet læringskontroll. Ingen warmstart fra gammel funksjon, ny fit,
TEST-tilgang eller edgegevinst autoriseres eller hevdes av dette dokumentet.
