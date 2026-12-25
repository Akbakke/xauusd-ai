"""Scoped zero-update ledger and prefix routes. No implicit admission or launch."""
import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

from gx1.audit import native_m5_hybrid_data_v1 as data
from gx1.audit import native_m5_hybrid_transformer_v1 as transformer
from gx1.audit import native_m5_post_hit_hit_lag_v1 as previous

diag, h, boot, need = previous.diag, previous.h, previous.boot, previous.need
read, ref = h.read, h.file_ref
DOC = h.REPO / "docs/NATIVE_M5_HYBRID_V1.md"
DATA = "M5_FIRST_PASSAGE_POST_HIT_HYBRID_DATA_20261225_001"
T = transformer.NAME
CHECK = "M5_FIRST_PASSAGE_POST_HIT_HYBRID_CHECK_20261225_001"


def side(name, suffix):
    return h.EVIDENCE / (name + "_" + suffix + ".json")


def protocol(name):
    if name == CHECK:
        return dict(question="Verify frozen TRAIN arrays, causal chronology, rechecks, factorization, loss and resampling.",
                    limit_seconds=900, model_forwards=0, training=False)
    need(name in (DATA, T), "HYBRID_ROLE")
    if name == DATA:
        return dict(question="Reconstruct every TRAIN T75 origin, clock, mask, price and missing reason. Verify annual target hashes.",
                    tasks=list(data.TASKS), score_years=[2022, 2023, 2024], minimum_d1=471,
                    limit_seconds=900, feature_cutoff_ns=int(data.END), training=False)
    return transformer.protocol()


def plan(name):
    qref = ref(side(name, "SOURCE_QUALIFICATION"))
    q, policy = read(qref), read(ref(h.POLICY))
    work = policy["current_work"]
    node = work["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    bound = goal["direction_program"]["hybrid_v1"]
    parent = q["parent"]
    lane = policy[q["parent_name"].lower()]
    terminal = read(parent, h.EVIDENCE / q["parent_name"] / "TERMINAL.json")
    h.head_clear(q["source_commit"])
    need(q["name"] == name and q["protocol"] == protocol(name)
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and q["cases_passed"] > 0 and not q["real_models_or_data_loaded"]
         and q["sources"] and all(ref(h.typed(x)) == x for x in q["sources"])
         and q["study"] == bound["study"] == ref(DOC)
         and qref == bound["qualification"][name] and not bound["scale_authority"]
         and lane == node[q["parent_name"].lower()] and parent == lane["terminal"]
         == work["latest_terminal"] == node["latest_terminal"]
         and terminal["plan"] == lane["plan"] and terminal["claim"] == lane["claim"]
         and terminal["remaining_invocations"] == lane["remaining_invocations"] == 0
         and not any([terminal["test_data_used"], terminal["relaunch_allowed"],
                      lane["execution_authorized"], lane["training_authorized"], lane["TEST_authorized"]])
         and (terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0 and terminal["source_unchanged"]
              or name == DATA and terminal["status"] == "ABORTED" and terminal["exit_code"] == 1
              and lane["state"] == "FAILED_CONSUMED" and "result" not in terminal),
         "HYBRID_AUTHORITY")
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=q["parent_name"])
    post = read(q["reboot"])
    obs = read(q["host_observation"])
    live = h.current_live_boot()
    need(post["after"] == live == obs["boot"] and post["status"] == "PASS_NEW_PHYSICAL_BOOT_QUALIFIED"
         and post["name"] == boot.IRECHECK and q["reboot"] == ref(boot.irecheck_boot().post_path)
         and obs["source_commit"] == q["source_commit"] and not obs["training_authority"]
         and obs["name"] == name and obs["blocker_count"] == 0
         and obs["observation"]["source"] == obs["observation"]["source_bookend"] == boot.passage_time_identity()[1]["qualified_collector"],
         "HYBRID_HOST")
    boot.require_idle_queue(obs["observation"], obs["nonexecuting_maintenance"])
    if name == CHECK:
        from gx1.audit import native_m5_hybrid_check_v1 as check
        need(q["parent_name"] == boot.HYBRID["hyreport"] and
             parent == goal["evidence"]["post_hit_hyreport"]["terminal"], "HYBRID_CHECK_PARENT")
        args = check.bindings(policy)
    else:
        args = (data if name == DATA else transformer).bindings(policy)
    refs = [q["host_observation"], q["reboot"], q["study"], *args["evidence"]]
    if name == T:
        need(q["parent_name"] == DATA and parent == goal["evidence"]["post_hit_hybrid_data"]["terminal"],
             "HYBRID_PREFIX_PARENT")
        rt = ref(transformer.RUNTIME)
        runtime = read(rt)
        core = transformer.cuda.core
        core.future_cuda_require_runtime(runtime)
        saved = read(read(transformer.REFERENCE)["plan"])["metadata"]["runtime"]
        need(runtime["source_commit"] == q["source_commit"]
             and all(runtime[k] == live[k] for k in ("wsl_boot_id", "physical_windows_boot_id"))
             and all(runtime[k] == saved[k] for k in ("gpu", "library_versions")), "HYBRID_RUNTIME")
        args.update(runtime=rt, metadata=dict(runtime=runtime))
        refs.append(rt)
    return dict(args, name=name, source_commit=q["source_commit"], parent_terminal=parent,
                previous_terminal=parent, parent_plan=lane["plan"], parent_final=lane["final_archive"],
                protocol=protocol(name), output_root=str(h.EVIDENCE/name), expected_boot=live,
                reboot=q["reboot"], evidence=refs, maximum_invocations=1, qualification=qref,
                TEST_authorized=False, dev_scored=False, training_authorized=False,
                optimizer_updates=0, selection=False, scaling_authorized=False)


class FrozenPrefix:
    NAME, ROOT, PLAN, FILES = T, transformer.ROOT, transformer.PLAN, transformer.FILES
    QUALIFICATION = transformer.QUALIFICATION
    measure = staticmethod(transformer.measure)
    check_result = staticmethod(transformer.check_result)

    @property
    def PARENT(self):
        return read(ref(self.QUALIFICATION))["parent"]

    def plan(self):
        return plan(self.NAME)


prefix = FrozenPrefix()


if __name__ == "__main__":
    need(sys.dont_write_bytecode and sys.argv[1:] in (["run"], ["check"]), "HYBRID_CLI")
    name, run = DATA, data.measure
    if sys.argv[1:] == ["check"]:
        from gx1.audit import native_m5_hybrid_check_v1 as check
        name, run = CHECK, check.measure
        sys.argv[1] = "run"
    qualification = read(ref(side(name, "SOURCE_QUALIFICATION")))
    h.fresh(read(qualification["host_observation"])["observation"]["completed_utc"])
    diag.execute(name, qualification["parent"], lambda: plan(name), run, FIREWALL)
