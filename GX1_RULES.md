# Regler

Gjelder så lenge prosjektet er parkert. De eldre reglene ligger i git-merket `archive/before-parking-20270102`.

1. **Ingen pris- eller markedsdata fra og med 1. juli 2026 leses eller røres.** Gullpriser fra 2027 er hvelvet til prøven i [docs/PHASE_1D_2027_V1.md](docs/PHASE_1D_2027_V1.md). De hentes ikke før brukeren har sagt ja, tidligst 9. september 2028. Juli–desember 2026 forblir stengt.
2. **Ingen får se hva de låste modellene sier om 2027 og 2028 før prøven.** De læres ikke på nytt og endres ikke.
3. **Dette slettes eller endres aldri:**
   - `/home/andre2/GX1_RUNS/PHASE_1D_2027_V1_MODELS`
   - `/home/andre2/GX1_RUNS/PHASE_1D_2027_V1_DEV_20270102_004` og `/home/andre2/GX1_RUNS/PHASE_1D_2027_V1_DEV_20270102_004_ANSWER`
   - `C:\Users\Andre\GX1_2027_MODELLER`
   - `/home/andre2/src/GX1_ENGINE`. Der ligger git-lageret til dette prosjektet.
4. **De 59 kodefilene i `LOCK.json` endres ikke.** Bare `gx1/data/checked.py` får nye sjekksummer, slik planen sier. Nytt arbeid legges i nye filer.
5. **Ingen ordre, paper eller live.** Ingen modell er godkjent for handel. Skal handel prøves, gjelder den strenge dommeren `gx1/judge/net_move.py` fra git-merket: snittbevegelse etter spread og uten gulloppgangen, sikkert over 0 både for 2016–juni 2026 og fra 2022 alene.
6. **År vi har sett på før, er ikke bevis.** Bare urørte priser er det. Skal noe nytt prøves, skrives plan og krav ferdig og legges på GitHub før tallene leses, og det kjøres én gang.
7. **Bare stolper som var lukket**, brukes. Aldri M1 til retning.
8. **Rådata, modeller og hemmeligheter legges aldri på GitHub.** Aldri force-push.
9. **Én tung jobb om gangen**, gjennom `scripts/gx1_capped_run.sh`. Vakten for skjermkortet i Windows skal stå på.
