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


if __name__ == "__main__":
    unittest.main()
