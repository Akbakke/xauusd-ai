from gx1.audit import native_m5_price_fact_pairwise_up_june_inputs_v1 as work


def test_train_heads_bound_by_final_members_without_preclaim_payload_read(monkeypatch):
    def ref(name):
        return work.june.pin(work.TRAIN + "/" + name, "1" * 64)

    stats = {"rows": 354550}
    claim, result, manifest = ref("CLAIM.json"), ref("FROZEN_FIT.json"), ref("FINAL.json")
    heads, prediction = ref("FROZEN_HEADS.json"), ref("TRAIN_FORECAST.npz")
    members = {bound["path"]: bound["sha256"] for bound in (heads, prediction)}
    terminal = {"plan": work.TRAIN_PLAN, "result": result, "claim": claim,
                "remaining_invocations": 0, "relaunch_allowed": False}
    plan = {"name": work.TRAIN, "metadata": {"fit_statistics": stats},
            "native_training_authorized": False, "test_data_used": False,
            "TRAIN_rows": 354550, "optimizer_updates_per_arm": 3694}
    fit = {"plan": work.TRAIN_PLAN, "claim": claim, "frozen_heads": heads,
           "forecast": {"arrays": prediction}, "TRAIN_only": True, "test_data_used": False,
           "NN_forwards": 0, "june_outcome_rows": 0, "score": {"archived_sci005_scores_exact": True},
           "measured": {"frozen_state_preserved_in_forecast": True, "score_calls": 0, "rows": 354550,
                        "batches_per_arm": 3694, "optimizer_updates": dict.fromkeys(work.ARMS, 3694), "NN_forwards": 0}}

    reads = []

    def read(binding, expected=None):
        reads.append(binding)
        return {work.TRAIN_PLAN["path"]: plan, result["path"]: fit}[binding["path"]]

    monkeypatch.setattr(work.host, "read", read)
    monkeypatch.setattr(work.june, "complete_archive", lambda *_: (terminal, members, manifest))
    bound, parents = work._frozen_heads(stats)
    assert bound == heads
    assert reads == [work.TRAIN_PLAN, result]
    assert heads not in parents and prediction not in parents
