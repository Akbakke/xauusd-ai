"""Focused synthetic CPU tests; no genuine payload, model, checkpoint or fit."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
from gx1.audit import native_m5_first_hit_direction_audit_v1 as audit


def ledger(n=3, start="2021-01-04T12:00"):
    issue = int(np.datetime64(start, "ns").astype(np.int64)) + np.arange(n, dtype=np.int64) * audit.targets.TICK_NS
    end = np.full((n, 2), 48, np.int16)
    return {"issue_ns": issue, "source_rows": np.arange(n, dtype=np.int64),
            "risk_end_lead": end, "event_lead": np.zeros((n, 2), np.int16),
            "first_observed_positive_lead": np.zeros((n, 2), np.int16),
            "risk_mark_atr": np.full((n, 2, 2), np.nan, np.float64),
            "risk_mark_available_ns": np.full((n, 2), -1, np.int64),
            "risk_prefix_available_ns": issue[:, None] + end.astype(np.int64) * audit.targets.TICK_NS,
            "censor_code": np.ones((n, 2), np.int8)}


def set_hit(value, row, side, lead):
    value["event_lead"][row, side] = value["risk_end_lead"][row, side] = lead
    value["first_observed_positive_lead"][row, side] = lead
    value["censor_code"][row, side] = 0
    value["risk_mark_atr"][row, side] = [0., 1.]
    at = value["issue_ns"][row] + lead * audit.targets.TICK_NS
    value["risk_mark_available_ns"][row, side] = value["risk_prefix_available_ns"][row, side] = at


def set_unknown(value, row, side, end=0, seen=0):
    value["risk_end_lead"][row, side] = end
    value["event_lead"][row, side] = 0
    value["first_observed_positive_lead"][row, side] = seen
    value["censor_code"][row, side] = 2 if end else 3
    value["risk_prefix_available_ns"][row, side] = value["issue_ns"][row] + end * audit.targets.TICK_NS if end else -1


def prediction(value, z=0.):
    n = len(value["issue_ns"])
    return {"issue_ns": value["issue_ns"].copy(), "source_rows": value["source_rows"].copy(),
            audit.LOGITS: np.full((n, 48, 2), z, np.float32), audit.VALID: np.ones((n, 48, 2), bool)}


def constants(probability=.5):
    prior = np.full((48, 2), probability, np.float64)
    z = np.log(prior) - np.log1p(-prior)
    latents = np.zeros((48, 2, 3), np.float32)
    latents[:, :, 0] = z
    return {"hazard_probability_float64": prior.tolist()}, {"factory_latent_bias_float32": latents.tolist()}


def validate(value):
    return audit.targets.validate_prefix_ledger_arrays(
        value, expected_rows=len(value["issue_ns"]), horizon_minutes=audit.HORIZONS,
        lower_ns=int(value["issue_ns"][0]), observation_cutoff_ns=int(value["issue_ns"][-1] + 49 * audit.targets.TICK_NS),
        issue_ns_sha256=audit.digest(value["issue_ns"]), source_rows_sha256=audit.digest(value["source_rows"]))


class CDFTests(unittest.TestCase):
    def test_zero_logits_integrate_hazard_not_softmax_sides(self):
        data = ledger(1)
        cdf, opened = audit.cdf_from_logits(prediction(data)[audit.LOGITS], data["issue_ns"])
        expected = -np.expm1(-np.log(2.) * np.arange(1, 49))
        np.testing.assert_array_equal(opened, np.ones((1, 48), bool))
        np.testing.assert_allclose(cdf[0, :, 0], expected, rtol=4*np.finfo(float).eps, atol=0.)
        np.testing.assert_array_equal(cdf[:, :, 0], cdf[:, :, 1])
        self.assertGreater(cdf[0, 3].sum(), 1.)

    def test_weekly_closure_and_dst_use_declared_bar_start(self):
        for stamp in ("2021-01-10T22:55", "2021-06-06T21:55"):
            with self.subTest(stamp=stamp):
                data = ledger(1, stamp)
                cdf, opened = audit.cdf_from_logits(prediction(data)[audit.LOGITS], data["issue_ns"])
                self.assertFalse(opened[0, 0])
                self.assertTrue(opened[0, 1])
                np.testing.assert_array_equal(cdf[0, 0], [0., 0.])
                np.testing.assert_array_equal(cdf[0, 1], [.5, .5])

    def test_cdf_has_no_future_observation_arguments(self):
        known, missing = ledger(2), ledger(2)
        for row in range(2):
            for side in range(2):
                set_unknown(missing, row, side)
        p = prediction(known)
        a, _ = audit.cdf_from_logits(p[audit.LOGITS], known["issue_ns"])
        b, _ = audit.cdf_from_logits(p[audit.LOGITS], missing["issue_ns"])
        np.testing.assert_array_equal(a, b)
        self.assertFalse(audit.occurrence_labels(missing, 48)[1].any())
        self.assertTrue(audit.occurrence_labels(known, 48)[1].all())

    def test_f32_factory_and_f64_prior_remain_distinct(self):
        data = ledger(1)
        stats, initial = constants(.13)
        z = np.asarray(initial["factory_latent_bias_float32"], np.float32)[:, :, 0]
        p = prediction(data)
        p[audit.LOGITS][0] = z
        result = audit.audit_population(p, data, stats, initial)
        means = result["pooled"]["means"]
        self.assertEqual(means["model_F32"], means["own_INITIAL_F32"])
        self.assertNotEqual(means["own_INITIAL_F32"][0], means["frozen_TRAIN_F64_constant"][0])

    def test_extreme_logits_are_finite_without_clipping(self):
        data = ledger(1)
        p = prediction(data)
        p[audit.LOGITS][:, :, 0] = 1000
        p[audit.LOGITS][:, :, 1] = -1000
        cdf, _ = audit.cdf_from_logits(p[audit.LOGITS], data["issue_ns"])
        np.testing.assert_array_equal(cdf[0, :, 0], np.ones(48))
        np.testing.assert_array_equal(cdf[0, :, 1], np.zeros(48))

    def test_wrong_precision_or_nonfinite_logits_fail(self):
        data = ledger(1)
        z = prediction(data)[audit.LOGITS]
        with self.assertRaises(RuntimeError):
            audit.cdf_from_logits(z.astype(np.float64), data["issue_ns"])
        z[0, 0, 0] = np.nan
        with self.assertRaises(RuntimeError):
            audit.cdf_from_logits(z, data["issue_ns"])


class TruthAndScoreTests(unittest.TestCase):
    def test_event_boundary_and_both_sides_are_not_exclusive(self):
        data = ledger(1)
        set_hit(data, 0, 0, 3)
        set_hit(data, 0, 1, 4)
        validate(data)
        y, known = audit.occurrence_labels(data, 2)
        self.assertTrue(known.all())
        self.assertFalse(y.any())
        np.testing.assert_array_equal(audit.occurrence_labels(data, 3)[0], [[True, False]])
        np.testing.assert_array_equal(audit.occurrence_labels(data, 4)[0], [[True, True]])

    def test_gap_occurrence_is_positive_without_exact_time_or_marks(self):
        data = ledger(1)
        set_unknown(data, 0, 0, end=2, seen=5)
        validate(data)
        self.assertFalse(audit.occurrence_labels(data, 3)[1][0, 0])
        y, known = audit.occurrence_labels(data, 5)
        self.assertTrue(y[0, 0] and known[0, 0])
        self.assertEqual(data["event_lead"][0, 0], 0)
        self.assertTrue(np.isnan(data["risk_mark_atr"][0, 0]).all())

    def test_zero_event_alone_is_not_a_negative_label(self):
        data = ledger(1)
        set_unknown(data, 0, 0)
        y, known = audit.occurrence_labels(data, 1)
        self.assertFalse(y[0, 0] or known[0, 0])
        self.assertTrue(known[0, 1])

    def test_unknown_is_excluded_on_same_cohort_for_every_reference(self):
        data = ledger(3)
        set_unknown(data, 0, 0)
        set_unknown(data, 1, 0)
        set_unknown(data, 1, 1)
        validate(data)
        forecasts = {key: np.full((3, 48, 2), value, np.float64)
                     for key, value in zip(audit.REFERENCES, (.1, .2, .3))}
        result = audit.score_packet(data, forecasts)
        self.assertEqual(result["counts"][0].tolist(), [3, 1, 0, 0, 0, 1, 0, 1, 1])
        for index, key in enumerate(audit.REFERENCES):
            q = (.1, .2, .3)[index]
            np.testing.assert_allclose(result["squared_error_sums"][key][0], [2*q*q, q*q, 0.])

    def test_direct_brier_decomposes_into_activity_and_direction(self):
        data = ledger(1)
        set_hit(data, 0, 0, 1)
        p = np.ones((1, 48, 2), np.float64)
        result = audit.score_packet(data, {key: p.copy() for key in audit.REFERENCES})
        np.testing.assert_array_equal(result["squared_error_sums"]["model_F32"][0], [1., .25, .25])

    def test_all_unknown_means_are_undefined_not_zero(self):
        data = ledger(1)
        for side in range(2):
            set_unknown(data, 0, side)
        result = audit.audit_population(prediction(data), data, *constants())
        self.assertEqual(result["pooled"]["means"]["model_F32"], [[None, None, None]] * 48)
        self.assertFalse(result["no_hit_is_FLAT"])

    def test_b96_tail_and_utc_day_week_partition_close(self):
        data = ledger(100, "2021-01-04T23:55")
        result = audit.audit_population(prediction(data), data, *constants())
        self.assertEqual(result["rows"], 100)
        self.assertEqual(len(result["blocks"]["day_UTC"]), 2)
        self.assertEqual(list(result["blocks"]["week_start_Monday_UTC"]), ["2021-01-04"])
        self.assertTrue(all(row[0] == row[1] == 100 for row in result["pooled"]["counts"]))
        self.assertEqual(result["pooled"]["means"]["model_F32"], result["pooled"]["means"]["own_INITIAL_F32"])

    def test_shifted_axes_or_invalid_predictions_fail(self):
        data = ledger(2)
        p = prediction(data)
        p["source_rows"] += 1
        with self.assertRaises(RuntimeError):
            audit.audit_population(p, data, *constants())
        p = prediction(data)
        p[audit.VALID][0, 0, 0] = False
        with self.assertRaises(RuntimeError):
            audit.audit_population(p, data, *constants())

    def test_ledger_availability_and_censor_identity_fail_closed(self):
        data = ledger(1)
        data["censor_code"][0, 0] = 3
        with self.assertRaises(ValueError):
            validate(data)
        data = ledger(1)
        set_hit(data, 0, 0, 1)
        data["risk_mark_available_ns"][0, 0] += audit.targets.TICK_NS
        with self.assertRaises(ValueError):
            validate(data)



class FirstSideTests(unittest.TestCase):
    def test_first_side_boundary_nohit_samebar_and_order_unknown_partition(self):
        data = ledger(5)
        set_hit(data, 0, 0, 2)
        set_hit(data, 0, 1, 4)
        set_hit(data, 1, 1, 2)
        set_hit(data, 1, 0, 4)
        set_hit(data, 2, 0, 2)
        set_hit(data, 2, 1, 2)
        set_unknown(data, 4, 0, end=1)
        validate(data)
        before = audit.first_side_labels(data, 1)
        self.assertEqual(int(before[2].sum()), 5)
        up, down, nohit, samebar, unknown, strata = audit.first_side_labels(data, 2)
        np.testing.assert_array_equal(up, [True, False, False, False, False])
        np.testing.assert_array_equal(down, [False, True, False, False, False])
        np.testing.assert_array_equal(nohit, [False, False, False, True, False])
        np.testing.assert_array_equal(samebar, [False, False, True, False, False])
        np.testing.assert_array_equal(unknown, [False, False, False, False, True])
        self.assertEqual(int(strata["known_only_one_occurrence"].sum()), 2)
        self.assertEqual(int(audit.first_side_labels(data, 4)[5]["later_both_occurrence"].sum()), 2)
        for lead in (0, 49):
            with self.assertRaises(RuntimeError):
                audit.first_side_labels(data, lead)

    def test_opposite_prefix_is_required_even_when_both_later_observed(self):
        data = ledger(2)
        set_hit(data, 0, 0, 2)
        set_unknown(data, 0, 1, end=1, seen=4)
        set_hit(data, 1, 1, 2)
        set_unknown(data, 1, 0, end=1, seen=4)
        validate(data)
        up, down, nohit, samebar, unknown, strata = audit.first_side_labels(data, 4)
        self.assertFalse((up | down | nohit | samebar).any())
        self.assertTrue(unknown.all())
        self.assertTrue(audit.occurrence_labels(data, 4)[0].all())
        self.assertFalse(any(value.any() for value in strata.values()))

    def test_known_first_survives_later_gap_and_positive_occurrence(self):
        data = ledger(2)
        set_hit(data, 0, 0, 2)
        set_unknown(data, 0, 1, end=3, seen=6)
        set_hit(data, 1, 1, 2)
        set_unknown(data, 1, 0, end=3, seen=6)
        validate(data)
        self.assertTrue(audit.first_side_labels(data, 3)[5]["known_only_one_occurrence"].all())
        at5 = audit.first_side_labels(data, 5)
        self.assertTrue((at5[0] | at5[1]).all())
        self.assertTrue(at5[5]["other_side_occurrence_UNKNOWN"].all())
        at6 = audit.first_side_labels(data, 6)
        self.assertTrue((at6[0] | at6[1]).all())
        self.assertTrue(at6[5]["later_both_occurrence"].all())

    def test_exact_auc_ties_reversal_and_absent_class(self):
        y = np.asarray([False, True, False, True])
        z = np.asarray([0., 1., 1., 2.], np.float64)
        self.assertEqual(audit.exact_auc(z, y), .875)
        self.assertEqual(audit.exact_auc(-z, y), .125)
        self.assertEqual(audit.exact_auc(np.ones(4), y), .5)
        self.assertIsNone(audit.exact_auc(z, np.ones(4, bool)))
        self.assertIsNone(audit.exact_auc(z[:0], y[:0]))
        self.assertIn("gx1/audit/native_future_state_accuracy_bias_metrics_v1.py", audit.REQUIRED_OWNERS)

    def test_all_horizon_auc_is_full_population_and_risk_never_filters(self):
        data = ledger(100, "2021-01-10T23:55")
        for row in range(100):
            side = 0 if row < audit.BATCH else 1
            set_hit(data, row, side, 1)
            set_hit(data, row, 1-side, 2)
            data["risk_mark_atr"][row, side] = [row / 100., row / 100. + 1.]
        p = prediction(data)
        for row in range(100):
            side = 0 if row < audit.BATCH else 1
            p[audit.LOGITS][row, :, side] = 1.
            p[audit.LOGITS][row, :, 1-side] = -1.
        result = audit.audit_first_side_population(p, data, *constants())
        self.assertEqual(result["pooled"]["AUC"]["model_F32"][0], 1.)
        self.assertEqual(result["pooled"]["AUC"]["own_INITIAL_F32"], [.5] * 48)
        self.assertEqual(result["pooled"]["counts"][0], [100, 100, 96, 4, 0, 0, 0])
        strata = result["pooled"]["strata"]
        self.assertEqual(strata["known_only_one_occurrence"]["counts"][0], [100, 96, 4])
        self.assertEqual(strata["later_both_occurrence"]["counts"][1], [100, 96, 4])
        self.assertIsNone(strata["later_both_occurrence"]["AUC"]["model_F32"][0])
        self.assertEqual(strata["later_both_occurrence"]["AUC"]["model_F32"][1], 1.)
        self.assertEqual(len(result["blocks"]["day_UTC"]), 2)
        self.assertEqual(len(result["blocks"]["week_start_Monday_UTC"]), 2)
        self.assertIsNone(result["blocks"]["day_UTC"]["2021-01-10"]["AUC"]["model_F32"][0])
        self.assertEqual(result["blocks"]["day_UTC"]["2021-01-11"]["AUC"]["model_F32"][0], 1.)
        for grouped in result["blocks"].values():
            combined = sum(np.asarray(packet["counts"], np.int64) for packet in grouped.values())
            np.testing.assert_array_equal(combined, result["pooled"]["counts"])
        marks = result["pooled"]["descriptive_first_side_prehit_MAE_bounds"][0]
        self.assertEqual([value["count"] for value in marks], [96, 4])
        self.assertGreater(marks[0]["max_bounds_atr"][1], 1.)
        self.assertFalse(result["cross_side_independence_assumed"])
        self.assertFalse(result["no_hit_is_FLAT"])

    def test_f32_initial_score_identity_and_f64_reference_precision(self):
        data = ledger(4)
        for row in range(4):
            set_hit(data, row, row % 2, 1)
        stats, initial = constants(.13)
        initial["factory_latent_bias_float32"][0][0][0] = float(np.float32(.3))
        p = prediction(data)
        p[audit.LOGITS][:] = np.asarray(initial["factory_latent_bias_float32"], np.float32)[:, :, 0]
        original = audit._first_side_report
        captured = []
        def observe(ledger_value, scores, **kwargs):
            if kwargs["include_strata"]:
                np.testing.assert_array_equal(scores["model_F32"], scores["own_INITIAL_F32"])
                self.assertFalse(np.array_equal(scores["own_INITIAL_F32"], scores["frozen_TRAIN_F64_constant"]))
                captured.append(True)
            return original(ledger_value, scores, **kwargs)
        with mock.patch.object(audit, "_first_side_report", side_effect=observe):
            result = audit.audit_first_side_population(p, data, stats, initial)
        self.assertEqual(captured, [True])
        self.assertEqual(result["pooled"]["AUC"]["model_F32"], result["pooled"]["AUC"]["own_INITIAL_F32"])

    def test_nohit_and_unknown_support_do_not_invent_auc_or_marks(self):
        data = ledger(2)
        for side in range(2):
            set_unknown(data, 1, side)
        result = audit.audit_first_side_population(prediction(data), data, *constants())
        self.assertEqual(result["pooled"]["counts"][0], [2, 0, 0, 0, 1, 0, 1])
        self.assertEqual(result["pooled"]["coverage_of_all_rows"], [0.] * 48)
        for values in result["pooled"]["AUC"].values():
            self.assertEqual(values, [None] * 48)
        for marks in result["pooled"]["descriptive_first_side_prehit_MAE_bounds"]:
            for side in marks:
                self.assertEqual(side["count"], 0)
                self.assertEqual(side["mean_bounds_atr"], [None, None])

    def test_new_population_reuses_axis_valid_and_contrast_domain_gates(self):
        data = ledger(2)
        p = prediction(data)
        p["source_rows"] += 1
        with self.assertRaises(RuntimeError):
            audit.audit_first_side_population(p, data, *constants())
        p = prediction(data)
        p[audit.VALID][0, 0, 0] = False
        with self.assertRaises(RuntimeError):
            audit.audit_first_side_population(p, data, *constants())
        scores = {key: np.zeros((2, 48), np.float64) for key in audit.REFERENCES}
        scores["model_F32"][0, 0] = np.nan
        with self.assertRaises(RuntimeError):
            audit._first_side_report(data, scores, include_strata=False, include_risk=False)

    def test_new_exact_identity_and_scope_do_not_reopen_completed_audit(self):
        self.assertEqual(audit.NAME, "M5_FIRST_HIT_FIRST_SIDE_AUDIT_20261207_001")
        self.assertEqual(audit.SCHEMA, "gx1_native_m5_first_hit_first_side_audit_v1")
        self.assertEqual(Path(audit.SCOPE["path"]).name, "M5_FIRST_HIT_FIRST_SIDE_SOURCE_SCOPE_20261207_001.json")
        self.assertEqual(audit.SCOPE["sha256"], "400d58bb2c30854ed95c9ac72c4d3a7f4ac9c89d840db62d7462160259682147")


class StorageAndGuardTests(unittest.TestCase):
    def archive(self, root):
        data = prediction(ledger(2))
        data[audit.MARKS] = np.zeros((2, 48, 2, 2), np.float32)
        path = root / "prediction.npz"
        np.savez(path, **data)
        headers = {key: {"shape": list(value.shape), "dtype": value.dtype.str, "sha256": audit.digest(value)}
                   for key, value in data.items()}
        return path, headers

    def test_selected_decode_skips_prediction_marks(self):
        with tempfile.TemporaryDirectory() as folder:
            path, headers = self.archive(Path(folder))
            counts = dict.fromkeys(("NPZ_file_SHA_checks", "NPZ_archive_decodes", "NPZ_arrays_decoded"), 0)
            original = np.lib.npyio.NpzFile.__getitem__
            def observed(archive, key):
                self.assertNotEqual(key, audit.MARKS)
                return original(archive, key)
            with mock.patch.object(np.lib.npyio.NpzFile, "__getitem__", observed):
                arrays = audit.load_arrays(audit.ref(path), headers, audit.PRED_KEYS, counts)
            self.assertEqual(set(arrays), set(audit.PRED_KEYS))
            self.assertEqual(counts, {"NPZ_file_SHA_checks": 1, "NPZ_archive_decodes": 1, "NPZ_arrays_decoded": 4})

    def test_archive_sha_array_sha_and_extra_key_are_distinct_gates(self):
        with tempfile.TemporaryDirectory() as folder:
            path, headers = self.archive(Path(folder))
            counts = dict.fromkeys(("NPZ_file_SHA_checks", "NPZ_archive_decodes", "NPZ_arrays_decoded"), 0)
            bad = {"path": str(path), "sha256": "0" * 64}
            with self.assertRaises(RuntimeError):
                audit.load_arrays(bad, headers, audit.PRED_KEYS, counts)
            headers[audit.LOGITS]["sha256"] = "0" * 64
            with self.assertRaises(RuntimeError):
                audit.load_arrays(audit.ref(path), headers, audit.PRED_KEYS, counts)
            path, headers = self.archive(Path(folder))
            del headers[audit.MARKS]
            with self.assertRaises(RuntimeError):
                audit.load_arrays(audit.ref(path), headers, audit.PRED_KEYS, counts)

    def test_strict_json_duplicate_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "metadata.json"
            path.write_text('{"a":1,"a":2}')
            with self.assertRaises(Exception):
                audit.read(audit.ref(path))
            link = root / "alias.json"
            link.symlink_to(path)
            with self.assertRaises(RuntimeError):
                audit.ref(link)

    def test_payload_guard_denies_preflight_writes_unbound_and_model_import(self):
        plan = {"inputs": {key: {"path": "/synthetic/" + key + ".npz"} for key in audit.NPZ_INPUTS}}
        with mock.patch.object(audit.sys, "addaudithook") as register:
            state = audit.install_payload_guard(plan)
        check = register.call_args.args[0]
        path = plan["inputs"]["train_prediction"]["path"]
        with self.assertRaises(PermissionError):
            check("open", (path, "r", 0))
        state["enabled"] = True
        check("open", (path, "r", 0))
        self.assertEqual(state["binary_opens"], 1)
        for args in ((path, "w", 0), ("/unbound/weights.pt", "r", 0)):
            with self.assertRaises(PermissionError):
                check("open", args)
        with self.assertRaises(PermissionError):
            check("import", ("torch",))

    def test_noncanonical_reference_shape_rejected(self):
        with self.assertRaises(RuntimeError):
            audit.typed({"path": "relative.json", "sha256": "0" * 64})
        with self.assertRaises(RuntimeError):
            audit.typed({"path": "/absolute.json", "sha256": "0" * 64, "alias": True})


class ParentLineageTests(unittest.TestCase):
    def documents(self):
        keys = ("task_contract", "train_certificate", "train_targets", "fit_statistics", "initial_result",
                "initial_terminal", "dev_certificate", "dev_targets", "dev_evaluation_contract")
        plan = {"inputs": {key: {"path": "/synthetic/" + key + ".json", "sha256": str(i) * 64}
                           for i, key in enumerate(keys)}}
        refs = plan["inputs"]
        initial_plan = {"path": "/synthetic/INITIAL_PLAN.json", "sha256": "a" * 64}
        docs = {"train_plan": {"inputs": {"task_contract": refs["task_contract"],
                 "target_certificate": refs["train_certificate"], "target_arrays": refs["train_targets"],
                 "fit_statistics": refs["fit_statistics"], "initial_result": refs["initial_result"],
                 "initial_terminal": refs["initial_terminal"]}},
                "dev_plan": {"inputs": {"task_contract": refs["task_contract"],
                 "target_certificate": refs["train_certificate"], "fit_statistics": refs["fit_statistics"],
                 "initial_result": refs["initial_result"], "initial_terminal": refs["initial_terminal"],
                 "eval_certificate": refs["dev_certificate"], "eval_arrays": refs["dev_targets"],
                 "eval_contract": refs["dev_evaluation_contract"], "recipe_reference": initial_plan}},
                "initial_result": {"plan": initial_plan}, "initial_terminal": {"plan": initial_plan}}
        return plan, docs

    def test_exact_saved_parents_accepted(self):
        audit.require_parent_input_bindings(*self.documents())

    def test_other_train_target_or_statistics_rejected(self):
        for key in ("target_arrays", "target_certificate", "fit_statistics", "initial_result"):
            with self.subTest(key=key):
                plan, docs = self.documents()
                docs["train_plan"]["inputs"][key] = {"path": "/different/population.json", "sha256": "f" * 64}
                with self.assertRaisesRegex(RuntimeError, "PARENT_INPUT_LINEAGE:train"):
                    audit.require_parent_input_bindings(plan, docs)

    def test_other_dev_target_or_contract_rejected(self):
        for key in ("eval_arrays", "eval_certificate", "eval_contract"):
            with self.subTest(key=key):
                plan, docs = self.documents()
                docs["dev_plan"]["inputs"][key] = {"path": "/different/development.json", "sha256": "f" * 64}
                with self.assertRaisesRegex(RuntimeError, "PARENT_INPUT_LINEAGE:dev"):
                    audit.require_parent_input_bindings(plan, docs)

    def test_initial_terminal_or_factory_plan_mismatch_rejected(self):
        plan, docs = self.documents()
        docs["initial_terminal"]["plan"] = {"path": "/different/INITIAL.json", "sha256": "f" * 64}
        with self.assertRaisesRegex(RuntimeError, "INITIAL_PLAN_LINEAGE"):
            audit.require_parent_input_bindings(plan, docs)
        plan, docs = self.documents()
        docs["dev_plan"]["inputs"]["recipe_reference"] = {"path": "/different/INITIAL.json", "sha256": "f" * 64}
        with self.assertRaisesRegex(RuntimeError, "INITIAL_PLAN_LINEAGE"):
            audit.require_parent_input_bindings(plan, docs)


def truth_coverage_inputs():
    value = ledger(6)
    stamps = ["2021-01-04T12:05", "2022-01-03T12:05", "2023-01-02T12:05",
              "2024-01-02T12:05", "2025-01-02T12:05", "2025-01-02T12:10"]
    issue = np.asarray(stamps, dtype="datetime64[ns]").astype(np.int64)
    value["issue_ns"] = issue
    value["risk_prefix_available_ns"] = issue[:, None] + value["risk_end_lead"].astype(np.int64) * audit.targets.TICK_NS
    set_hit(value, 0, 0, 1)
    set_hit(value, 2, 1, 3)
    set_hit(value, 3, 0, 1); set_hit(value, 3, 1, 1)
    set_unknown(value, 4, 0, seen=2); set_unknown(value, 4, 1, seen=2)
    set_hit(value, 5, 0, 1); set_hit(value, 5, 1, 3)
    horizon = np.asarray([5, 15, 60, 240, 1440], np.int64)
    duration = horizon * 60_000_000_000
    origin = np.asarray([0, 0, 0, 120, 1320], np.int64) * 60_000_000_000
    starts = ((issue[:, None] - origin[None] + duration[None] - 1) // duration[None]) * duration[None] + origin[None]
    state = {"issue_ns": issue.copy(),
             "activity_known": np.ones((6, 5), bool), "activity": np.zeros((6, 5), bool),
             "side_known": np.zeros((6, 5), bool), "side_up": np.zeros((6, 5), bool),
             "state_window_complete": np.ones((6, 5), bool),
             "provider_hlc_observed": np.zeros((6, 5), bool),
             "state_hlc_observed": np.ones((6, 5), bool),
             "target_start_ns": starts, "validity_ns": starts + duration[None]}
    state["state_window_complete"][4, 2] = False
    state["provider_hlc_observed"][4, 2] = True
    for key in ("activity_known", "activity", "side_known", "side_up"):
        state[key][4, 2] = True
    state["state_window_complete"][5, 1] = state["state_hlc_observed"][5, 1] = False
    state["activity"][5, 1] = True
    path = {"issue_ns": issue.copy(), "source_rows": value["source_rows"].copy(),
            "horizon_minutes": horizon, "endpoint_ns": issue[:, None] + duration[None],
            "terminal_observed": np.ones((6, 5), bool),
            "terminal_move_price": np.repeat(np.asarray([1., -1., 0., 2., -2., 0.])[:, None], 5, axis=1),
            "path_observed": np.ones((6, 5), bool),
            "mfe_price": np.tile(np.asarray([1., -1.]), (6, 5, 1)),
            "pre_mfe_mae_lower_price": np.zeros((6, 5, 2), np.float64),
            "pre_mfe_mae_upper_price": np.ones((6, 5, 2), np.float64)}
    path["path_observed"][1] = False
    for key in ("mfe_price", "pre_mfe_mae_lower_price", "pre_mfe_mae_upper_price"):
        path[key][1] = np.nan
    path["terminal_observed"][2] = False
    path["terminal_move_price"][2] = np.nan
    cutoff = int(np.datetime64("2026-01-01", "ns").astype(np.int64))
    return value, state, path, cutoff


class TruthObjectiveCoverageTests(unittest.TestCase):
    def report(self):
        value, state, path, cutoff = truth_coverage_inputs()
        return audit.audit_truth_objective_coverage(value, state, path, cutoff_ns=cutoff)

    def test_all48_partition_year_closure_and_exact_training_mask_headers(self):
        report = self.report()
        self.assertEqual(report["pooled"]["first_side_partition"][0], [2, 0, 2, 1, 1])
        self.assertEqual(report["pooled"]["first_side_partition"][2], [2, 1, 1, 1, 1])
        self.assertEqual(report["first_side_horizon_minutes"], audit.HORIZONS)
        self.assertEqual([report["years"][str(y)]["rows"] for y in range(2021, 2026)], [1, 1, 1, 1, 2])
        pooled = np.asarray(report["pooled"]["first_side_partition"])
        yearly = sum(np.asarray(v["first_side_partition"]) for v in report["years"].values())
        np.testing.assert_array_equal(pooled, yearly)
        np.testing.assert_array_equal(pooled.sum(axis=1), np.full(48, 6))
        for tf, values in report["pooled"]["timeframes"].items():
            for group in ("state_facts", "issue_path_facts"):
                for key, packet in values[group].items():
                    yearly_packets = [v["timeframes"][tf][group][key] for v in report["years"].values()]
                    self.assertEqual(packet["rows"], sum(v["rows"] for v in yearly_packets))
                    np.testing.assert_array_equal(
                        np.asarray(packet["all48_first_side_membership"]),
                        sum(np.asarray(v["all48_first_side_membership"]) for v in yearly_packets))
        # Unique native target starts remain separate cohort set cardinalities.
        up = np.zeros((6, 48), bool); up[[0, 5]] = True
        known = up.copy(); known[2, 2:] = True
        for key, expected in (("first_UP", up), ("first_side_known", known)):
            self.assertEqual(report["first_side_supervision_headers"][key],
                             {"shape": [6, 48], "dtype": "|b1", "sha256": audit.digest(expected)})

    def test_known_FLAT_and_first_known_overlap_is_membership_not_truth_agreement(self):
        report = self.report()
        flat = report["pooled"]["timeframes"]["M5"]["state_facts"]["FLAT"]
        self.assertEqual(flat["rows"], 6)
        self.assertEqual(flat["all48_first_side_membership"][0], [2, 4])
        self.assertEqual(flat["all48_first_side_membership"][2], [3, 3])
        self.assertFalse(report["membership_is_truth_agreement"])
        self.assertFalse(report["no_hit_or_unknown_is_FLAT"])

    def test_terminal_and_path_gaps_remain_independent_in_both_directions(self):
        report = self.report()
        facts = report["pooled"]["timeframes"]["M5"]["issue_path_facts"]
        self.assertEqual(facts["terminal_known"]["rows"], facts["path_known"]["rows"])
        self.assertEqual(facts["terminal_known"]["all48_first_side_membership"][2], [2, 3])
        self.assertEqual(facts["path_known"]["all48_first_side_membership"][2], [3, 2])

    def test_provider_restored_known_side_and_partial_ACTIVE_without_HLC_are_retained(self):
        report = self.report()
        h1 = report["pooled"]["timeframes"]["H1"]["state_facts"]
        self.assertEqual(h1["provider_restored_without_native_complete"]["rows"], 1)
        self.assertEqual(h1["UP"]["rows"], 1)
        self.assertEqual(h1["UP"]["all48_first_side_membership"][0], [0, 1])
        m15 = report["pooled"]["timeframes"]["M15"]["state_facts"]
        self.assertEqual(m15["ACTIVE"]["rows"], 1)
        self.assertEqual(m15["ACTIVE"]["all48_first_side_membership"][0], [1, 0])
        self.assertEqual(m15["state_hlc_observed"]["rows"], 5)
        self.assertEqual(report["state_contract_sha256"], "58fd7f15bdf35646680829a718caa2991f2029ed99f48030e3a85c86aae380c5")

    def test_native_window_delay_unique_bars_and_D1_unmatched_are_explicit(self):
        report = self.report()
        tf = report["pooled"]["timeframes"]
        self.assertEqual(tf["H4"]["matched_first_side_horizon_minutes"], 240)
        self.assertEqual(tf["H4"]["native_window_geometry"]["state_equals_issue_anchored_RAW_window_rows"], 0)
        self.assertEqual(tf["H4"]["native_window_geometry"]["target_start_after_issue_rows"], 6)
        self.assertEqual(tf["M15"]["state_facts"]["activity_known"]["rows"], 6)
        self.assertEqual(tf["M15"]["state_facts"]["activity_known"]["unique_native_target_start_ns"], 5)
        self.assertIsNone(tf["D1"]["matched_first_side_horizon_minutes"])
        for group in ("state_facts", "issue_path_facts"):
            self.assertTrue(all(v["matched_issue_duration_membership"] is None for v in tf["D1"][group].values()))
        self.assertFalse(report["repeated_TF_issues_are_independent_native_bars"])

    def test_signed_MFE_negative_zero_positive_and_price_bounds_have_no_clamp(self):
        report = self.report()
        tf = report["pooled"]["timeframes"]["M5"]
        self.assertEqual(tf["issue_path_facts"]["signed_MFE_UP_positive"]["rows"], 5)
        self.assertEqual(tf["issue_path_facts"]["signed_MFE_DOWN_negative"]["rows"], 5)
        self.assertEqual(tf["issue_path_facts"]["signed_MFE_DOWN_zero"]["rows"], 0)
        self.assertEqual(tf["issue_path_facts"]["terminal_UP"]["rows"], 2)
        self.assertEqual(tf["issue_path_facts"]["terminal_zero"]["rows"], 1)
        self.assertEqual(tf["issue_path_facts"]["terminal_DOWN"]["rows"], 2)
        self.assertEqual(tf["pre_MFE_MAE_price_bounds"]["validated_side_cells"], 10)
        self.assertTrue(tf["pre_MFE_MAE_price_bounds"]["finite_0_le_lower_le_upper"])

    def test_bad_axes_shapes_types_and_invalid_known_facts_are_rejected(self):
        faults = (
            ("state_axis", lambda l, s, p: s["issue_ns"].__setitem__(0, s["issue_ns"][0] + audit.targets.TICK_NS)),
            ("source_axis", lambda l, s, p: p["source_rows"].__setitem__(0, 999)),
            ("horizons", lambda l, s, p: p["horizon_minutes"].__setitem__(0, 10)),
            ("dtype", lambda l, s, p: s.update(activity_known=s["activity_known"].astype(np.int8))),
            ("shape", lambda l, s, p: p.update(mfe_price=np.ones((6, 5), np.float64))),
            ("side_without_ACTIVE", lambda l, s, p: s["side_known"].__setitem__((0, 0), True)),
            ("HLC_union", lambda l, s, p: s["state_hlc_observed"].__setitem__((4, 2), False)),
            ("known_window_cutoff", lambda l, s, p: s["validity_ns"].__setitem__((0, 0), int(np.datetime64("2026-01-01", "ns").astype(np.int64)))),
            ("native_M15_duration", lambda l, s, p: s["validity_ns"].__setitem__((0, 1), s["target_start_ns"][0, 1] + 60_000_000_000)),
            ("terminal_nan", lambda l, s, p: p["terminal_move_price"].__setitem__((0, 0), np.nan)),
            ("path_nan", lambda l, s, p: p["mfe_price"].__setitem__((0, 0, 0), np.nan)),
            ("negative_lower", lambda l, s, p: p["pre_mfe_mae_lower_price"].__setitem__((0, 0, 0), -1.)),
            ("reversed_bounds", lambda l, s, p: p["pre_mfe_mae_upper_price"].__setitem__((0, 0, 0), -1.)),
            ("wrong_endpoint", lambda l, s, p: p["endpoint_ns"].__setitem__((0, 0), 0)))
        for name, mutate in faults:
            value, state, path, cutoff = truth_coverage_inputs()
            mutate(value, state, path)
            with self.subTest(fault=name), self.assertRaisesRegex(RuntimeError, "TRUTH_COVERAGE"):
                audit.audit_truth_objective_coverage(value, state, path, cutoff_ns=cutoff)
        value, state, path, cutoff = truth_coverage_inputs()
        state["state_window_complete"][0, 0] = state["state_hlc_observed"][0, 0] = False
        with self.assertRaisesRegex(RuntimeError, "KNOWN_FACTS"):
            audit.audit_truth_objective_coverage(value, state, path, cutoff_ns=cutoff)

    def test_supplied_arrays_unchanged_and_no_loader_or_publication_is_called(self):
        value, state, path, cutoff = truth_coverage_inputs()
        originals = [{key: array.copy() for key, array in item.items()} for item in (value, state, path)]
        with mock.patch.object(audit, "load_arrays", side_effect=AssertionError("NO_IO")), \
                mock.patch.object(audit, "read", side_effect=AssertionError("NO_JSON_READ")), \
                mock.patch.object(audit, "publish", side_effect=AssertionError("NO_PUBLICATION")):
            audit.audit_truth_objective_coverage(value, state, path, cutoff_ns=cutoff)
        for item, original in zip((value, state, path), originals):
            for key in item:
                np.testing.assert_array_equal(item[key], original[key])


if __name__ == "__main__":
    unittest.main()
