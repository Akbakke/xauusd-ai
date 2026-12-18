# GX1 – gjeldende overlevering

Kun `/home/andre2/src/GX1_CURRENT`, branch `work/gx1-current`.
NEXT_RUN_POLICY.json eier status og admisjon. Root eier policy, launch og Git.
E=/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001.

## Status 18. desember 2026

**Avsluttet uten oppskalering.** Ingen aktiv eller klargjort plan. Trening er
stengt. Ingen relansering, ny kalibrering, modellutvelgelse eller tilgang til TEST.
Siste engangsplan `M5_HISTORICAL_PATH_PAIRED_20261218_001` er forbrukt.
Kilde `3879183638f0`, TERMINAL `679ffa4db63e`, RESULT `7c0f861c65b7`,
FINAL `e79f739567bc`, 164,25 s, null oppdateringer, uendrede vekter.
Begge lokale arkiver er verifisert på samme disk. Se `latest_paired_path_audit`
og `paired_path_goal` under `current_work.direction_low_adverse_work`.

[Mål, kontroll av ti prioriteringer og tall](docs/PATH_SESSION_EVENTS.md) ·
[Forrige kontroll av 288 horisonter og 24 kostnadsfall](docs/PATH_SESSION_EVENT_COUNTS.md) ·
[Betinget analyse](docs/PATH_CONDITIONAL_AUDIT.md) ·
[Prisbaner, indikatorer og feltkart](docs/PATH_FORECAST_AUDIT.md).

## Hva siste kontroll avklarte

105 315 gjenbrukte DEV-utstedelser i 2025 og januar–juni 2026. Ingen uavhengig
bekreftelse. Alle sju prisstørrelser og de ukjente cellene ble reprodusert på
alle 288 horisonter. Frosne signaler og sammenligninger mot lokal videreføring
stemte med forrige kjøring.

- **Markedstid.** I 404 arkiverte svar var 1 146 av 1 146 daglige pauser tomme
  før lokal behandling. Dagens ukekalender gir null rader med både full bane og
  slutt ved 24 timer. Daglig NY-pause kl. 17–18 ville gitt 54 218 og 26 697.
  Dette er følsomhet. Ikke endre aktiv maske ut fra hull eller dagens åpningstider.
- **Størrelse og retning.** 96,14 % og 90,74 % av tidligere forbedring i
  normalisert MFE-feil skyldtes bredde. På alle observerbare baner slo
  bredden ATR på 251 og 0 av 288 horisonter. Asymmetri er ikke første side.
  Ved første 0,5 ATR-treff etter fem minutter slo fortegnet til A aldri LONG
  på de 287 mulige horisontene i noen av periodene. Behold treff i samme bar,
  manglende utfall og motbevegelsens to grenser separat.
- **Vending.** På nøyaktig de samme vendingsradene ga lukking mer enn
  videreføring i 4 av 24 kombinasjoner. Å åpne motsatt vei tapte mot lukking i
  24 av 24 og mot videreføring i 24 av 24. De tidligere 20 av 24 gjaldt andre
  rader med faktisk overgang til FLAT. Ingen selvstendig Exit-regel er påvist.
- **Modellvalg.** SCI005 og kompakt har ulike treningsår, mål, rader, batcher
  og oppdateringer. Bruk `native_m5_event_probability_v1.matched_evidence`
  med autentiserte kvitteringer. GC-profilen introduserer 57 eksterne felt og
  bytter D1-kilde. Bruk `gc_comparison` før påstand om separat tilleggsverdi.

## Gjenværende arbeid og grenser

1. Fremskaff versjonert dokumentasjon på OANDA practice XAU_USD/M5/MBA
   med kjent publisering, mottak og gyldighet for hele perioden. Bruk
   `require_daily_evidence`. Behold ukekalender, gjenåpningsbar og UNKNOWN
   frem til en ny kalender er særskilt kvalifisert. Ingen automatisk innsamling.
2. Hold retning, størrelse, første side, tid og preMAE atskilt. En senere
   sannsynlighetsmodell trenger egen identitet, INITIAL, ekte gradient og
   WARM/COLD. Ingen ny fit er innrømmet. Ikke velg horisont eller terskel på
   disse utviklingsperiodene. Bruk alle genuine familier og alle fem TF.
3. Krev sammenlignbare treningsarmer og kausal GC-støtte i alle 26 måneder
   uten endret makrogrunnlag. GC og ekstern makro er utsatt. Bevar fire egne
   D1-felt og H=L-maskeringen for nye kompakte funksjoner. Eldre vekter
   mangler denne normaliseringsrettelsen og skal ikke ommerkes.
4. Før uavhengig bekreftelse kreves en separat, urørt kilde med 252 brukbare
   D1-barer etter oppvarming i [fem-TF-protokollen](docs/NATIVE_FIVE_TF_PROSPECTIVE_DEV.md).
   Ingen slik periode er kvalifisert. M5/M15 og M15 første vending beholdes
   som utviklingskandidater. H4 første vending og sluttretning er ulike mål.
   Ingen ny radreplay av provider-HLC uten de manglende originale planene.
5. Før skalering må netto slå FLAT, første utførbare HOLD, LONG og lokal
   videreføring i begge perioder og alle kostnadsfall. Ingen økonomisk edge
   dokumentert. TEST fra 1. juli 2026 er forseglet. Ingen M1 til retning,
   Entry, Exit, live, paper, broker, ordre, spending eller promotion.

## Oppryddingsgrense og drift

Lokal Git-pakking frigjorde 851 908 KiB på ext4 ved å fjerne 7 073 verifiserte
løse duplikater. Alle objekter og referanser ble bevart. En eldre reflog-peker
`02dcf788` fra omstarten 18. november mangler lokalt og på GitHub. Den
gjenopprettede commiten `a2ee53d6` og grenens historikk er intakte. Ingen
reflog- eller historikkomskriving. Tidligere overlevering finnes i Git ved
`3879183638f0`. Eksakte kjøringsbindinger og brukte planer forblir i policy.

DATA/RUNS ryddes kun via retention-eieren etter regel 9. Bevar alle tidligere
autoritative bindinger, YEAR-arkiver, kontrollpunkter, SOURCE/FINAL, indirekte
referanser og originalkvitteringer. Ikke slett flerlenkede filer.
Bevar felles Git-lagring, SOURCE_DESIGN f4addbf1, tidligere Mac-SOURCE,
seks aktive SOURCE-par, sourcegap FINAL/produsent, controller 45da og aktive
tmp-kilder bc07/e64. Tidligere oppryddingskvittering ligger i
`/home/andre2/GX1_RUNS/GX1_CLEANUP_20261213_002/CLEANUP_SUMMARY.json`.

Én tung jobb gjennom capped runner. Kilde og policy fryses under kjøring.
Ingen aktiv resume-adgang. Les [GX1_RULES.md](GX1_RULES.md) og bruk
`bash scripts/gx1_handover.sh --check`. Metode i [NATIVE_LEARNING.md](docs/NATIVE_LEARNING.md).
