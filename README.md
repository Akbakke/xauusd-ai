# GX1

Målet er en fullautomatisk XAUUSD-bot med M5 Entry og kausal, lukket
M15/H1/H4/D1-kontekst. Kvalitet før antall: bullish LONG, bearish SHORT og
minst mulig MAE før gunstig MFE. Entry lærer prisforløp fra ett minutt til
mange timer; dager er støtte. LONG/SHORT/FLAT og avståtte muligheter skal
kunne etterprøves. M30 vurderes når tilført verdi kan måles.
Arbeidet nå er offline datakvalifisering og læring; handel er ikke lansert.

Aktiv første fase er prognose av framtidig OPP/NED/FLAT før Entry. Native
XAUUSD M5 er prognoseklokke, med kausalt lukkede M15/H1/H4/D1 og alle åtte
tekniske spesialistfamilier. Fire egne XAUUSD-D1-felt beholdes. GC og de57
eksterne makrofeltene er utsatt etter brukerens profilvalg29.11.2026.
Åpnings-/sluttfortegn beholdes som separate rå prisfakta; de er ikke alene den
aktive high–low-/aktivitets-/sidefasiten. Entry, Entry-Q og Exit kommer senere.
Alle genuine indikatorer skal kontrolleres til faktisk modellkonsum.

Den beholdte GC-kjeden omfatter26måneder MBP-1 med trades, BBO, order counts,
flow, volumprofil og footprint. Ukjent aggressor, dybde eller historikk
konstrueres aldri. Kilder og originale målinger beholdes for senere separat
kvalifisert sammenligning; de er ikke aktive inputs i den tekniske profilen.

Eneste arbeidsrepo er /home/andre2/src/GX1_CURRENT, branch work/gx1-current.
Les AGENTS.md og GX1_RULES.md før arbeid. Start med:

```bash
bash scripts/gx1_handover.sh --check
```

Skriptet viser det varige prosjektmålet, faktisk siste terminal, nåstatus og
kjøregrenser. CURRENT_HANDOVER.md samler siste gjort/ikke gjort/hindring/neste
steg. NEXT_RUN_POLICY.json eier eksakte bevisbindinger og arbeidsstatus.
Flere agenter får avgrensede oppgaver; én integrator og én capped tung jobb.

En kort regel-/CPU-/smoketest gir ingen generell konklusjon om prosjektets
muligheter. Kontroller data, TRAIN-fit, senere generalisering og nettoøkonomi
hver for seg. Originalkvitteringer og checkpoints bevares; Git eier historikken.
Ingen TEST-tilpasning, live/paper, broker, ordre, spending eller promotion.

Dokumentasjon: DOC_INDEX.md. Eiere: SYSTEM_MAP.md.
Datakrav: docs/DATA_CONTRACT.md. Metode: docs/NATIVE_LEARNING.md.
Indikator-/dekningsrevisjon: docs/FEATURE_AUDIT.md.

Kilde, kontrakter og fokuserte tester versjoneres. Rådata, vekter,
hemmeligheter og kjøringsoutput holdes utenfor repoet. Bruk
scripts/gx1_capped_run.sh og eksisterende maskinvarevakter. Stabile jobber
observeres omtrent hver15.–30.minutt eller sjeldnere; trygg omstart skjer
bare mellom fullførte jobber etter dokumentert maskinvid ledighet.
