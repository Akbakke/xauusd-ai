# GX1

Målet er en automatisk XAUUSD-bot som går inn på M5 og ser M15, H1, H4 og D1 i sammenheng. Kvalitet før antall. Bestillingen
står ordrett i [docs/ORIGINAL_PROJECT_GOAL.md](docs/ORIGINAL_PROJECT_GOAL.md).

Nå bygges retningen først, uten handler. Ingen modell er god nok til å handle på ennå, heller ikke de fire små fagfelt-modellene fra desember 2026.
[STATUS.md](STATUS.md) sier hvor vi står.

Start her:

```bash
bash scripts/gx1_handover.sh
```

- [STATUS.md](STATUS.md) – hva som gjelder nå, og de låste reglene.
- [GX1_RULES.md](GX1_RULES.md) og [AGENTS.md](AGENTS.md) – arbeidsreglene.
- [SYSTEM_MAP.md](SYSTEM_MAP.md) – hva som er i koden.
- [docs/RUN_LOG.md](docs/RUN_LOG.md) – alle kjøringer, en linje hver.
- [CURRENT_HANDOVER.md](CURRENT_HANDOVER.md) – historikken i detalj.
- [DOC_INDEX.md](DOC_INDEX.md) – resten av dokumentene.

Eneste arbeidsrepo er `/home/andre2/src/GX1_CURRENT`, gren `work/gx1-current`. Rådata, vekter, hemmeligheter og resultater fra
kjøringer holdes utenfor repoet. Tunge jobber går gjennom `scripts/gx1_capped_run.sh`, én om gangen. Ingen ordre, paper eller live.
