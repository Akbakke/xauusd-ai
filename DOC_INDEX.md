# Dokumentindeks

## Les ved overtakelse

- GX1_RULES.md og AGENTS.md / CLAUDE.md — bindende regler.
- CURRENT_HANDOVER.md — kun siste status, gjort/ikke gjort og neste steg.
- STATUS.md — hva som gjelder nå, og de låste reglene.
- docs/PROTECTED_PATHS.md — filer slettingsverktøyet ikke får slette.
- docs/FEATURE_MODULES_V1.md — feltene til de fire fagfelt-modellene, og hvordan de er kontrollert.
- docs/HUNDRED_PIPS_V1.md — retning på bevegelser på minst 100 pips: planen, kravet og resultatet.
- docs/FOUR_EXPERTS_V1.md — planen, kravet og resultatet for de fire fagfelt-modellene.
- docs/NET_MOVE_JUDGE_V1.md — dommeren, rettelsene C1–C8 og målingen av modellene vi har.
- docs/RUN_LOG.md — alle kjøringer, en linje hver.

Eldre sider har lenker og kommandoer til kode som bare finnes i git-taggen `archive/full-codebase-before-cleanup-20261230`. STATUS.md viser hvordan
en fil hentes tilbake.

`bash scripts/gx1_handover.sh --check` viser statussiden, koden,
jobber som går og ledig plass. `--verbose` legger til bare
den siste overleveringen. Gamle mål-/veikart-/renselogger finnes i Git.

## Les bare når oppgaven trenger det

- SYSTEM_MAP.md — retained kjede og eiere.
- docs/DATA_CONTRACT.md — kilder, kausalitet, lineage og normalisering.
- docs/LEARNING_GATE.md — læring, generalisering og økonomi.
- docs/NATIVE_LEARNING.md — gjenværende metode, ikke launchordre/daglig logg.
- [Ti prioriteringer for GX1](docs/PATH_SESSION_EVENTS.md) — markedstid, prisbredde, første treff, motbevegelse, vending og sammenligningsgrunnlag. [Horisont- og kostnadstall](docs/PATH_SESSION_EVENT_COUNTS.md).
- [Betinget retning og gjennomførbarhet](docs/PATH_CONDITIONAL_AUDIT.md) — tidsmål, sene ekstremer, felles modeller og netto fra første mulige inngang. [Alle horisonter](docs/PATH_CONDITIONAL_LEADS.md).
- [Prisbanerevisjon](docs/PATH_FORECAST_AUDIT.md) — fryste MFE-bidrag, klokker, økonomi, feltregister og ubeviste grenser.
- [Featurekontroll](docs/FEATURE_AUDIT.md) — feltkontrakter i `FIELD_CONTRACTS001` under bevisroten, rettelser og grenser. [Feltregisteret fra 17.10](docs/FEATURE_AUDIT_INVENTORY_20261017.json) er historisk kildebevis.
- docs/ENTRY_TARGET_AUDIT.md — uavhengige native/GC Entry-formler, rårekonstruksjon, kost-/klokkegap og GC-maskefrafall.
- docs/ENTRY_EVALUATION_CORRECTION.md — separate terminal-/kalendervarianter, v3-kostprojeksjon, L1-masker og P0-forberedelse.
- docs/GC_ORDER_FLOW_RESEARCH.md — pauset GC-kildeaudit/A/B/C-protokoll.
- docs/ENTRY_DIRECTION_SWING_PROGRAM_20261011.md — operatørvedtak 11.10 og swing-programmet (rekkefølge, lag, inputs, endepunkt).
- docs/NATIVE_D1_CONTEXT_HORIZON_DECISION_20261011.md — designbinding 11.10 (kveld): dag–ukers observert mål og ny D1-kontekstfamilie for native; bygget og målt til og med steg 5 (12.10).
- docs/NATIVE_D1_MINIMUM_LEARNING_PLAN_20261012.md — forhåndsregistrert plan 12.10: minimum Entry-only læring på 20-dagersmålet (P0 kode, P1 CPU-forberedelse, P2 GPU-campaign, P3 gjennomgang); ikke lansert.

## Beholdte immutable kilde-/designbindinger

Frosne configs/research/NATIVE_V38_* og GC-protokoller redigeres ikke for
dokumenthygiene. docs/RISK_OBJECTIVE_20260914.json var hash-bundet av den gamle policyfilen.
V29_EVENT_SURFACE_DESIGN_20260811.md, INDICATOR_FIDELITY_AUDIT_20260813.md og
PROJECT_DEEP_REVIEW_20260919.md er referert av beholdte kontrakteiere.
[Retningstesten](docs/PREREGISTERED_DIRECTION_TEST_20260820.md),
[makroreferansene](docs/MACRO_EVENT_BASELINES_PREREG_20260927.md) og
[de modellfrie referansene](docs/MODEL_FREE_BASELINES_PREREG_20260927.md)
hører til diagnoseverktøy som nå bare ligger i git-taggen. Ingen av dem er en aktuell kjøreordre.

Bevis-/retentionregistre, rådata, checkpoints og aktive inputmanifester er
ikke fylldokumenter. Avsluttede statusoppdateringer beholdes ikke som nye
repoarkiver; tidligere versjoner gjenopprettes fra Git.
