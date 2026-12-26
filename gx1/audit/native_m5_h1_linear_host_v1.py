"""One fresh physical boot and verified local archives for GX1 H1 linear research."""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from gx1.audit import native_m5_price_fact_order_codex_identity_v1 as codex
from gx1.audit import native_m5_price_fact_order_host_v1 as host

REPO, EVIDENCE, POLICY = host.REPO, host.EVIDENCE, host.POLICY
read, file_ref, publish, git = host.read, host.file_ref, host.publish, host.git
NAME = "M5_H1_DYNAMIC_LINEAR_20261213_001"
POLICY_KEY = "h1_dynamic_linear_control"
SCHEMA = "gx1_native_m5_h1_linear_host_v1"
ROOT = EVIDENCE / NAME
PLAN_PATH = EVIDENCE / (NAME + "_PLAN.json")
CODEX = {"path": str(codex.RECEIPT_PATH),
         "sha256": "c578014c94930de3bf943b2ae42be341f3503ff0d5c40a8d8a6aaf70aeb79bf1"}
PREVIOUS_TERMINAL = {"path": str(host.OUTPUT_ROOT / "TERMINAL.json"),
                     "sha256": "3b4be860e79ef36a71f498c5f620dfdc13d1d772d16d3d88efaaf69073774636"}
PREVIOUS_BOOT = {"path": str(host.BOOT_FILES["postboot_proof"]),
                 "sha256": "9448b9b2edd0bfbb42484c2538316c1b9a4fc56d5b78bed80521898a3b2e88a8"}


def need(ok, reason):
    if not ok:
        raise ValueError("H1_LINEAR_HOST_" + reason)


@dataclass(frozen=True)
class BootContext:
    """Exact campaign identity and physical-boot receipt paths."""

    name: str
    previous_terminal: dict[str, str]
    previous_boot: dict[str, str]
    policy_key: str
    shared_boot: dict | None = None

    @property
    def qual_path(self):
        return EVIDENCE / (self.name + "_SOURCE_QUALIFICATION.json")

    @property
    def scope_path(self):
        return EVIDENCE / (self.name + "_HOST_SCOPE.json")

    @property
    def host_root(self):
        return EVIDENCE / (self.name + "_PHYSICAL_REBOOT")

    @property
    def pre_path(self):
        return self.host_root / "PRE_INSPECTION.json"

    @property
    def intent_path(self):
        return self.host_root / "INTENT.json"

    @property
    def dispatch_path(self):
        return self.host_root / "DISPATCH.json"

    @property
    def post_path(self):
        return self.host_root / "POSTBOOT_PROOF.json"


DEFAULT_BOOT_CONTEXT = BootContext(NAME, PREVIOUS_TERMINAL, PREVIOUS_BOOT, POLICY_KEY)
QUAL_PATH, SCOPE_PATH, HOST_ROOT = (DEFAULT_BOOT_CONTEXT.qual_path, DEFAULT_BOOT_CONTEXT.scope_path,
                                  DEFAULT_BOOT_CONTEXT.host_root)
PRE_PATH, INTENT_PATH, DISPATCH_PATH, POST_PATH = (
    DEFAULT_BOOT_CONTEXT.pre_path, DEFAULT_BOOT_CONTEXT.intent_path,
    DEFAULT_BOOT_CONTEXT.dispatch_path, DEFAULT_BOOT_CONTEXT.post_path,
)
M5_CONTEXT_BOOT = BootContext(
    "M5_H1_M5_CONTEXT_20261213_001",
    {"path": str(EVIDENCE / "M5_H1_DIRECTION_POSTMORTEM_20261213_001" / "TERMINAL.json"),
     "sha256": "f8c331f623b7227aaf336ca1c1e0bb926208be1985d5baa9fd8e8c03f48a5da5"},
    {"path": str(POST_PATH),
     "sha256": "4ddb4af59ab2077d9f098676e0dda5904de243eb159b26c0626d7ec62174395c"},
    "h1_m5_context_control",
)
FIVE_TF_PROBABILITY_BOOT = BootContext(
    "M5_FIVE_TF_PROBABILITY_20261213_001",
    {"path": str(EVIDENCE / "M5_FIVE_TF_DIRECTION_LINKS_20261213_001" / "TERMINAL.json"),
     "sha256": "8eaccbc586f554fa0497572e3a5ad0b7fb6157b0962ef438c551f371dc8c509f"},
    {"path": str(M5_CONTEXT_BOOT.post_path),
     "sha256": "ce9024515b45b9258599ae76ccb06c8c6a82b22ba273dcfe04bcc73b727d4502"},
    "five_tf_probability_control",
)
FIVE_TF_NEWTON_BOOT = BootContext(
    "M5_FIVE_TF_NEWTON_20261213_001",
    {"path": str(EVIDENCE / FIVE_TF_PROBABILITY_BOOT.name / "TERMINAL.json"),
     "sha256": "b940b4e9b101a1abd1f92bc17466a1ee0b24706bfb6ef4f1af198aa0fa69b1c4"},
    {"path": str(FIVE_TF_PROBABILITY_BOOT.post_path),
     "sha256": "13c8898f03f975021c2f5a3f9f87720ac73765ec4b586d861dce9481a6d1783a"},
    "five_tf_newton_control",
)


FIVE_TF_FEATURE_BOOT = BootContext(
    "M5_FIVE_TF_FEATURE_RESIDUAL_20261213_001",
    {"path": str(EVIDENCE / "M5_D1_H4_OBSERVABILITY_20261213_001" / "TERMINAL.json"),
     "sha256": "56a469ffd45f205e71d6da75ff3118e8f4dca9dfe09d4fbf8f3327bc75387855"},
    {"path": str(FIVE_TF_NEWTON_BOOT.post_path),
     "sha256": "0de3c68accc61cd91fc8e49b1038637e63ce3fc2e6cb8477b924216b3eb16cc9"},
    "five_tf_feature_residual_control",
)


FIVE_TF_FEATURE_WARM_BOOT = BootContext(
    "M5_FIVE_TF_FEATURE_WARM_20261213_001",
    {"path": str(EVIDENCE / FIVE_TF_FEATURE_BOOT.name / "TERMINAL.json"),
     "sha256": "6ba39f7e1ebc4b09e779c76462f9ded3c51f922f65cdd06ffbac46380231b1b9"},
    {"path": str(FIVE_TF_FEATURE_BOOT.post_path),
     "sha256": "9cb19bd71c2f7d2490159f2ee47c6389d52f2142c4c73ba15a5f471f8cf10c35"},
    "five_tf_feature_warm_control",
)


FIVE_TF_INTERACTION_BOOT = BootContext(
    "M5_FIVE_TF_CONTEXT_INTERACTION_20261213_001",
    {"path": str(EVIDENCE / "M5_FIVE_TF_FEATURE_LATER_DEV_20261213_001/TERMINAL.json"),
     "sha256": "4fbdaf4d9007d18d208a58d130773390ba11130a3d0e156371d27f9660b30896"},
    {"path": str(FIVE_TF_FEATURE_WARM_BOOT.post_path),
     "sha256": "c2324c93d8e89a0a4b51bddaa20eee3940b991ad599aca1b0739ad7f97099f50"},
    "five_tf_context_interaction_control",
)


PROVIDER_D1_ABORTED_BOOT = BootContext(
    "M5_PROVIDER_D1_PROBABILITY_20261214_001",
    {"path": str(EVIDENCE / FIVE_TF_INTERACTION_BOOT.name / "TERMINAL.json"),
     "sha256": "29a64c0806a8193b7f570c5c2d825176918a130e6062a59932f69a88c04ef95e"},
    {"path": str(FIVE_TF_INTERACTION_BOOT.post_path),
     "sha256": "93b166d24abe0610539f773cd7a91d74e36b08dc7d5a8ec2c79e917cb205e9a0"},
    "provider_d1_probability_control",
)


PROVIDER_D1_BOOT = BootContext(
    "M5_PROVIDER_D1_PROBABILITY_20261214_002",
    {"path": str(EVIDENCE / PROVIDER_D1_ABORTED_BOOT.name / "TERMINAL.json"),
     "sha256": "9507070b03659e724bf1f91e7cc335b338645f98f60f97edfbb2802b2ca8b09d"},
    {"path": str(PROVIDER_D1_ABORTED_BOOT.post_path),
     "sha256": "f614a93b3f8c45217254f2603836a4ea4822a498ce4be2529905a9a0cf8be236"},
    "provider_d1_probability_control",
)



H4_CALIBRATION_BOOT = BootContext(
    "M5_H4_PROBABILITY_CALIBRATION_20261214_001",
    {"path": str(EVIDENCE / "M5_PROVIDER_D1_SIDE_REVIEW_20261214_001" / "TERMINAL.json"),
     "sha256": "9d13ddab930d03cd43fcc450d767552769bde54bb4f9afd80a738171b533ee90"},
    {"path": str(PROVIDER_D1_BOOT.post_path),
     "sha256": "1b617fbaa269e823778b4384d62e65b2d270c73863f504da479b704f0cea0ae1"},
    "h4_probability_calibration_control",
)


FIVE_TF_HISTORY_ORDER_BOOT = BootContext(
    "M5_FIVE_TF_HISTORY_ORDER_20261214_001",
    {"path": str(EVIDENCE / H4_CALIBRATION_BOOT.name / "TERMINAL.json"),
     "sha256": "57649d0f3c185f913961dffef5367444dc8566968808e4fcaf8eb6fc83feabb4"},
    {"path": str(H4_CALIBRATION_BOOT.post_path),
     "sha256": "c396659fabb971d937da9e9ef04706ef98c6978a7ca96a932b6ad7b8c67226d2"},
    "five_tf_history_order_control",
)


FROZEN_SEQUENCE_READOUT_BOOT = BootContext(
    "M5_FROZEN_NATIVE_SEQUENCE_READOUT_20261214_001",
    {"path": str(EVIDENCE / "M5_FROZEN_NATIVE_SEQUENCE_CUDA_CACHE_20261214_002" / "TERMINAL.json"),
     "sha256": "305ae54e107189cf607982c0ec86d9affd2da0c7f605f941ad49202b34e85164"},
    {"path": str(FIVE_TF_HISTORY_ORDER_BOOT.post_path),
     "sha256": "b857475970ace044820c4dfbe1d1d59d82f35e190c0cd6c06f983c1480667c17"},
    "frozen_native_sequence_readout_control",
)


D1_PROVIDER_SIDE_CONTRAST_BOOT = BootContext(
    "M5_D1_PROVIDER_SIDE_CONTRAST_20261214_001",
    {"path": str(EVIDENCE / "M5_D1_FROZEN_LABEL_SWAP_20261214_001" / "TERMINAL.json"),
     "sha256": "cc063fbeb1352829d4498369d502e997f2552e383d37feb4730469fc8c61df45"},
    {"path": str(FROZEN_SEQUENCE_READOUT_BOOT.post_path),
     "sha256": "d343f98696acd3cc1309a435ce4e5fd1feb0ac85d6abdf2f7fe639d536f915bb"},
    "d1_provider_side_contrast_control",
)


H4_STATE_LEVEL_BOOT = BootContext(
    "M5_H4_NATIVE_STATE_LEVEL_20261214_001",
    {"path": str(EVIDENCE / "M5_FROZEN_CONDITIONAL_RANK_REVIEW_20261214_002" / "TERMINAL.json"),
     "sha256": "e9b43a74f8819e609eecdcbdbd2b3b8a2a3a608d4e6703280d1298bbb0984069"},
    {"path": str(D1_PROVIDER_SIDE_CONTRAST_BOOT.post_path),
     "sha256": "40250c29e6c142ec4d2e8ac7b445a13fa2cd141789aeb0e45ec22abaa6261e79"},
    "h4_native_state_level_control",
)


TURN_QUIET_REFERENCE_BOOT = BootContext(
    "M5_FULL_DAY_TURN_QUIET_REFERENCE_20261214_002",
    {"path": str(EVIDENCE / H4_STATE_LEVEL_BOOT.name / "TERMINAL.json"),
     "sha256": "bc7d729aa484033be4354c9f4f72d96d4c263a497a6acf8437f9a85fe69aab65"},
    {"path": str(H4_STATE_LEVEL_BOOT.post_path),
     "sha256": "40e32e3379ab38ce3aad3bd44fdf484044f54bd1dca21beb9c21a518f59594a9"},
    "turn_quiet_reference_boot_control",
)


TURN_QUIET_READOUT_BOOT = BootContext(
    "M5_FROZEN_TURN_QUIET_READOUT_20261214_001",
    {"path": str(EVIDENCE / "M5_FULL_DAY_LATER_TARGETS_20261214_001/TERMINAL.json"),
     "sha256": "6f3ca338f248b5797e839fe9208595e7737059df3f4a3d7ba60c93a7594d15f3"},
    {"path": str(TURN_QUIET_REFERENCE_BOOT.post_path),
     "sha256": "72b8bfd1b460185204ba3e7bbc5fb65bfebf0c79fa29a56adb84149902e94b2d"},
    "turn_quiet_readout_boot_control",
)


M15_QUIET_OFFSET_BOOT = BootContext(
    "M5_M15_QUIET_OFFSET_20261214_001",
    {"path": str(EVIDENCE / "M5_FROZEN_M15_TURN_QUIET_VINTAGE_CROSS_20261214_001/TERMINAL.json"),
     "sha256": "fcb21b71b5af2ef667aede2de906e3ad1921dde55246e2e4e4fc86255cbea747"},
    {"path": str(TURN_QUIET_READOUT_BOOT.post_path),
     "sha256": "48f78af730558265e1b0668282a07c8553583500b7b55595b30bb5d1ca1b493a"},
    "m15_quiet_offset_control",
)


M15_QUIET_SLOPE_BOOT = BootContext(
    "M5_M15_QUIET_SLOPE_20261214_001",
    {"path": str(EVIDENCE / "M5_M15_QUIET_OFFSET_20261214_001/TERMINAL.json"),
     "sha256": "c8d536423875b1191b89ddca04026b766350339ddd5fc9cee6e36f40e5c85c63"},
    {"path": str(M15_QUIET_OFFSET_BOOT.post_path),
     "sha256": "0fd397a1ef7faca6305334bcd51b579721dc5218398ca76b3d1b858f5ec1a4f6"},
    "m15_quiet_slope_control",
)


M15_QUIET_BLEND_BOOT = BootContext(
    "M5_M15_QUIET_BLEND_20261214_001",
    {"path": str(EVIDENCE / "M5_M15_QUIET_SLOPE_20261214_001/TERMINAL.json"),
     "sha256": "037550d3b258855ffaa4acf0e2e04958bdd15fd7cb56a833ffc16f6a7cae5f58"},
    {"path": str(M15_QUIET_SLOPE_BOOT.post_path),
     "sha256": "1cb2089ca09a9c0df310b2dbddce091c96404bc4af63c2e8f08f0ea8bc164710"},
    "m15_quiet_blend_control",
)


M15_QUIET_LEAD_BLEND_BOOT = BootContext(
    "M5_M15_QUIET_LEAD_BLEND_20261214_001",
    {"path": str(EVIDENCE / "M5_M15_QUIET_BLEND_20261214_001/TERMINAL.json"),
     "sha256": "38d19592bd5dd85946408c4c8aea8089bf1ae8087c0983aed57e0e2423d0a96f"},
    {"path": str(M15_QUIET_BLEND_BOOT.post_path),
     "sha256": "30851625d3417a6aa14abb5eecdd787e7a694e26ca4a0b20d3e289af5f32c59c"},
    "m15_quiet_lead_blend_control",
)


M15_TURN_HAZARD_LEVEL_BOOT = BootContext(
    "M5_M15_TURN_HAZARD_LEVEL_20261214_001",
    {"path": str(EVIDENCE / "M5_M15_QUIET_LEAD_BLEND_20261214_001/TERMINAL.json"),
     "sha256": "f6a81a2cfb3c4a28fb62c63d4c5e90f23b176f6a978d90d965dfc29db7fdf636"},
    {"path": str(M15_QUIET_LEAD_BLEND_BOOT.post_path),
     "sha256": "3caa030c3853e38275a7242f5f3e34e3f0453b04da9779049f2e6ccc814922cd"},
    "m15_turn_hazard_level_control",
)


M15_TURN_CDF_LEVEL_BOOT = BootContext(
    "M5_M15_TURN_CDF_LEVEL_20261214_001",
    {"path": str(EVIDENCE / "M5_M15_TURN_HAZARD_LEVEL_20261214_001/TERMINAL.json"),
     "sha256": "823a8b324985a18be2e0a7015ef3f76eb0f72a8d35eebda92941d5b0e2262c6f"},
    {"path": str(M15_TURN_HAZARD_LEVEL_BOOT.post_path),
     "sha256": "b8a79c3ad96f369b285febc9dd6d40bf5b49652f67ec2a782f2f42531cd5ef8e"},
    "m15_turn_cdf_level_control",
)


M15_QUIET_FULL_LEAD_BOOT = BootContext(
    "M5_M15_QUIET_FULL_LEAD_20261214_001",
    {"path": str(EVIDENCE / "M5_FROZEN_M15_TURN_WEEK_RANK_20261214_001/TERMINAL.json"),
     "sha256": "55ebd56cf9e111f7168d5759397a5e90f75219b714c4e16f1cafa5c68c70869a"},
    {"path": str(M15_TURN_CDF_LEVEL_BOOT.post_path),
     "sha256": "3b534d947c443a4e2a7391c69b0fca46da185393a549de80d78cf3c624800c26"},
    "m15_quiet_full_lead_control",
)


M15_QUIET_NATIVE_LEAD_BOOT = BootContext(
    "M5_M15_QUIET_NATIVE_LEAD_20261214_001",
    {"path": str(EVIDENCE / M15_QUIET_FULL_LEAD_BOOT.name / "TERMINAL.json"),
     "sha256": "6da6b4f90c29406ecae52510cf696f1e93d56c54106efbf2102bb11d93e21f93"},
    {"path": str(M15_QUIET_FULL_LEAD_BOOT.post_path),
     "sha256": "cdc2464034b8258e7d0ae0901d6256c797152f0f28fc9a8395804f5474f8d8d0"},
    "m15_quiet_native_lead_control",
)


M15_QUIET_NATIVE_AFFINE_BOOT = BootContext(
    "M5_M15_QUIET_NATIVE_AFFINE_20261214_001",
    {"path": str(EVIDENCE / M15_QUIET_NATIVE_LEAD_BOOT.name / "TERMINAL.json"),
     "sha256": "0bed77dc53e110badb32515932df7ba8c4b29fa24c842f43f6ed0f773c640b55"},
    {"path": str(M15_QUIET_NATIVE_LEAD_BOOT.post_path),
     "sha256": "80ad76c4a4cbb431c51e17f12b626981e09f2783a9cadb15aff64442f58176f0"},
    "m15_quiet_native_affine_control",
)


H4_TURN_NATIVE_LEVEL_BOOT = BootContext(
    "M5_H4_TURN_NATIVE_LEVEL_20261214_001",
    {"path": str(EVIDENCE / "M5_FROZEN_H4_TURN_WEEK_RANK_20261214_001" / "TERMINAL.json"),
     "sha256": "40a3faa4ccfae5a5db6fc4f26ef0d06a9ab10d52f2a75834989df164f040defb"},
    {"path": str(M15_QUIET_NATIVE_AFFINE_BOOT.post_path),
     "sha256": "190d7e3ed58521b980603465167b52d07fc6f35a9940ead7be4092be25d2c562"},
    "h4_turn_native_level_control",
)


EARLY_DEV_FIT_BOOT = BootContext(
    "M5_EARLY_DEV_FIT_20261215_001",
    {"path": str(EVIDENCE / "M5_EARLY_DEV_DATA_20261215_001/TERMINAL.json"),
     "sha256": "b91b957e06dafecc69c919e5f3dd02a83467ad72fda9aa43b3c3e022a6dd2d9d"},
    {"path": str(H4_TURN_NATIVE_LEVEL_BOOT.post_path),
     "sha256": "265a8decf8eec46478c254a60fdeb3dd02e4d7679b130935c4502eef72e56459"},
    "m5_early_dev_fit_20261215_001",
)


EARLY_DEV_FIT_REQUALIFIED_BOOT = BootContext(
    "M5_EARLY_DEV_FIT_20261218_002",
    {"path": str(EVIDENCE / "M5_PRICE_FACT_AUX0_FIVE_SIDE_YEAR_REPEAT_RESUME_20261217_002/TERMINAL.json"),
     "sha256": "8d64c584103f989c5a0d69f57517aeb680174cf94ce03400713102fde08a6775"},
    {"path": str(EVIDENCE / "M5_PRICE_FACT_AUX0_FIVE_SIDE_YEAR_REPEAT_RESUME_20261217_002_PHYSICAL_REBOOT/POSTBOOT_PROOF.json"),
     "sha256": "1d8bdddaab01cb7dd8def727df62e4f3893721ee74d551f05d42be3c3ad30da2"},
    "m5_early_dev_fit_20261218_002",
)


EARLY_DEV_CALIBRATION_BOOT = BootContext(
    "M5_EARLY_DEV_CALIBRATION_FIT_20261218_001",
    {"path": str(EVIDENCE / "M5_EARLY_DEV_SCORE_20261218_001/TERMINAL.json"),
     "sha256": "7ec904f7363e202bab7f55e06d30abfa4b3c3b847a0e6ca64632bebfc5178ef2"},
    {"path": str(EVIDENCE / "M5_EARLY_DEV_FIT_20261218_002_PHYSICAL_REBOOT/POSTBOOT_PROOF.json"),
     "sha256": "32fe85c20a8c683ab4f754b5aeeded9717f6408bae1fea2fc177e6f2ee9f0d54"},
    "m5_early_dev_calibration_fit_20261218_001",
)


HISTORICAL_FOLD_DATA_NAME = "M5_HISTORICAL_CALIBRATION_DATA_20261218_001"
HISTORICAL_FOLD_NAME = "M5_HISTORICAL_CALIBRATION_FOLDS_20261218_002"
HISTORICAL_PATH_LEARNING_DATA = "M5_HISTORICAL_PATH_LEARNING_DATA_20261218_001"
HISTORICAL_PATH_CHRONO_CALIBRATION_NAME = "M5_HISTORICAL_PATH_CHRONO_CALIBRATION_20261218_001"
HISTORICAL_PATH_LEARNING_NAME = "M5_HISTORICAL_PATH_LEARNING_FIT_20261218_001"
HISTORICAL_ALL_TF_NAME = "M5_HISTORICAL_CALIBRATION_ALL_TF_20261218_001"
HISTORICAL_FOLD_FAILED = {
    "path": str(EVIDENCE / "M5_HISTORICAL_CALIBRATION_FOLDS_20261218_001/TERMINAL.json"),
    "sha256": "d6fda65e7ba1447e2e5ccde942a9c92b7439a39aad8c98a7106e4a552b9015fc",
}
HISTORICAL_FOLD_DIAGNOSIS = {
    "path": str(EVIDENCE / "M5_HISTORICAL_FOLD_2021_PREFIX_SIDE_SOLVER_DIAG_20261218_001.json"),
    "sha256": "aeb650f81baaab505e81302774b131ba3c42f24dc7a7646f9d85a2d8561a0daa",
}


def historical_fold_boot():
    return BootContext(
        HISTORICAL_FOLD_NAME,
        HISTORICAL_FOLD_FAILED,
        {"path": str(EVIDENCE / "M5_HISTORICAL_CALIBRATION_FOLDS_20261218_001_PHYSICAL_REBOOT/POSTBOOT_PROOF.json"),
         "sha256": "c695e48544fa518a4fdd7f2c78583727297bca475fbee6c9c5e7eabb764e81c4"},
        HISTORICAL_FOLD_NAME.lower(),
    )


def historical_all_tf_boot():
    return BootContext(
        HISTORICAL_ALL_TF_NAME,
        {"path": str(EVIDENCE / HISTORICAL_FOLD_NAME / "TERMINAL.json"),
         "sha256": "b07e2267baae91906024cfe54d08fdc62f5aa6dad972f95772a78b17c42e41bd"},
        {"path": str(EVIDENCE / (HISTORICAL_FOLD_NAME + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json"),
         "sha256": "6674b127a558c5947b7c2095a43a2c98c03eb0c78e3e651fdc49da9de4567132"},
        HISTORICAL_ALL_TF_NAME.lower(),
    )


def historical_path_learning_boot():
    terminal = host.file_ref(EVIDENCE / HISTORICAL_PATH_LEARNING_DATA / "TERMINAL.json")
    record = host.read(terminal)
    need(record["status"] == "COMPLETE" and record["exit_code"] == 0
         and record["remaining_invocations"] == 0 and record["test_data_used"] is False,
         "COMPLETED_HISTORICAL_PATH_LEARNING_DATA")
    return BootContext(
        HISTORICAL_PATH_LEARNING_NAME, terminal,
        {"path": str(EVIDENCE / (HISTORICAL_ALL_TF_NAME + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json"),
         "sha256": "2b671a9b78be2be724085b6704a81465c4aa668d2051e95cd77d6e53f75deeb9"},
        HISTORICAL_PATH_LEARNING_NAME.lower(),
    )


def historical_path_chrono_calibration_boot():
    return BootContext(
        HISTORICAL_PATH_CHRONO_CALIBRATION_NAME,
        {"path": str(EVIDENCE / "M5_HISTORICAL_PATH_RESIDUAL_CALIBRATION_20261218_001/TERMINAL.json"),
         "sha256": "ec6dae89c87f1fcc1b946f68489cd13739723d766d1c652518e7301733b5771f"},
        {"path": str(EVIDENCE / (HISTORICAL_PATH_LEARNING_NAME + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json"),
         "sha256": "95658cdc8ccb6a0669334449a6dceca07cdcae71ce21be32171a130765a31c7f"},
        HISTORICAL_PATH_CHRONO_CALIBRATION_NAME.lower(),
    )


AUX0_SIDE_READOUT_FIT_BOOT = BootContext(
    "M5_PRICE_FACT_AUX0_SIDE_READOUT_FIT_20261215_003",
    {"path": str(EVIDENCE / "M5_PRICE_FACT_AUX0_SIDE_CAPTURE_CUDA_FULL_20261215_001" / "TERMINAL.json"),
     "sha256": "b0f65b4f991a138013f764bbf20d50a3dfebe404bd708a72c904591d43513906"},
    EARLY_DEV_FIT_BOOT.previous_boot,
    "m5_price_fact_aux0_side_readout_fit_20261215_003",
)


AUX0_PERSISTENCE_OFFSET_FIT_BOOT = BootContext(
    "M5_PRICE_FACT_AUX0_PERSISTENCE_OFFSET_FIT_20261215_001",
    {"path": str(EVIDENCE / "M5_PRICE_FACT_AUX0_PERSISTENCE_JUNE_DEV_20261215_001" / "TERMINAL.json"),
     "sha256": "9817508233139cb749a40e0674ff95de06bf176c5d1ab2e023ff0189c01e52c8"},
    {"path": str(AUX0_SIDE_READOUT_FIT_BOOT.post_path),
     "sha256": "210a4ffe7d01cc5e974679ddb8d79469716669a6629b777842e8ac358088cabb"},
    "m5_price_fact_aux0_persistence_offset_fit_20261215_001",
)


PAIRWISE_UP_FIT_BOOT = BootContext(
    "M5_PRICE_FACT_AUX0_PAIRWISE_UP_TRAIN_20261216_001",
    {"path": str(EVIDENCE / "M5_PRICE_FACT_AUX0_CENTERED_UP_TRAIN_HEAD_SCORE_20261216_001" / "TERMINAL.json"),
     "sha256": "a1b3861158e175be54fe3433333dece703cc5d643766c24ad9c447d96436e21f"},
    {"path": str(EVIDENCE / "M5_PRICE_FACT_AUX0_CENTERED_UP_SCI_20261215_001_PHYSICAL_REBOOT" /
                 "POSTBOOT_PROOF.json"),
     "sha256": "71201b62d09e401a602d157846b0398214da54d3acc2ebb99487b61657fac8e6"},
    "m5_price_fact_aux0_pairwise_up_train_20261216_001",
)


WHOLE_H1_WARM_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_WARM_20261216_001"
WHOLE_H1_COLD_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_COLD_20261216_001"
WHOLE_H1_SCI_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_SCI_20261216_001"
WHOLE_H1_WARM_BOOT = BootContext(
    WHOLE_H1_WARM_NAME,
    {"path": str(EVIDENCE / "M5_PRICE_FACT_AUX0_WHOLE_H1_SUPPORT_20261216_002" / "TERMINAL.json"),
     "sha256": "04a0083f30d8a481484c98c538a21fe01c5dd2e6e844e6fb4a21f43b78bdab73"},
    {"path": str(PAIRWISE_UP_FIT_BOOT.post_path),
     "sha256": "4483bc080895cf46db72ba62fa261ddb0b5435e1f4d5ca045f9e7550aa522bf1"},
    WHOLE_H1_WARM_NAME.lower(),
)


def whole_h1_cold_boot():
    warm = WHOLE_H1_WARM_BOOT
    return BootContext(WHOLE_H1_COLD_NAME, file_ref(EVIDENCE / warm.name / "TERMINAL.json"),
                       file_ref(warm.post_path), WHOLE_H1_COLD_NAME.lower())


WHOLE_H1_SCI_BOOT = BootContext(
    WHOLE_H1_SCI_NAME,
    {"path": str(EVIDENCE / WHOLE_H1_COLD_NAME / "TERMINAL.json"),
     "sha256": "dad676745d8b5c0ca5497cc38acfe5531077730f4c1977c080379727aaca3ffe"},
    {"path": str(EVIDENCE / (WHOLE_H1_COLD_NAME + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json"),
     "sha256": "88b82226f9ffd02782ab279b3a02beb840602daf19905a56eb29111227f5d44e"},
    WHOLE_H1_SCI_NAME.lower(),
)


WHOLE_H1_SCI_RECOVERY_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_SCI_20261216_002"
WHOLE_H1_SCI_RECOVERY_PLAN = {
    "path": str(EVIDENCE / (WHOLE_H1_SCI_NAME + "_PLAN.json")),
    "sha256": "2b0f2ba8575e44ee831d8b60e587ca0e607b9d172d363d1dc1a222f08265c32c",
}
WHOLE_H1_SCI_RECOVERY_STOP = {
    "path": str(EVIDENCE / (WHOLE_H1_SCI_NAME + "_GUARD_STOP.json")),
    "sha256": "289e00e3d4db1473000d3d38746a73a5f0f635b077181b35daf4c7b6ea93c7d6",
}
WHOLE_H1_SCI_RECOVERY_FINAL = {
    "path": str(EVIDENCE / (WHOLE_H1_SCI_NAME + "_GUARD_STOP_FINAL.receipt.json")),
    "sha256": "9fb028ef6a7c55e1d7f29f26f7e73835f20d3fba6c356ccad9b2fc5c90942e8c",
}
WHOLE_H1_SCI_RECOVERY_CLAIM = {
    "path": str(EVIDENCE / WHOLE_H1_SCI_NAME / "CLAIM.json"),
    "sha256": "14a0afabbf66ad93849b043671657370427a1d8346de771fb7e0668cf213aa7c",
}
WHOLE_H1_SCI_RECOVERY_PREVIOUS_BOOT_ID = 74
WHOLE_H1_SCI_RECOVERY_BOOT = BootContext(
    WHOLE_H1_SCI_RECOVERY_NAME, WHOLE_H1_SCI_BOOT.previous_terminal,
    {"path": str(WHOLE_H1_SCI_BOOT.post_path),
     "sha256": "1316a2388fd4e5340d734b8ccc4682c82eb53982b3be4c681ee20b29f8b816b1"},
    WHOLE_H1_SCI_RECOVERY_NAME.lower(),
)


WHOLE_H1_YEAR_WARM_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_YEAR_WARM_20261216_002"
WHOLE_H1_YEAR_COLD_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_YEAR_COLD_20261216_001"
WHOLE_H1_YEAR_WARM_BOOT = BootContext(
    WHOLE_H1_YEAR_WARM_NAME,
    {"path": str(EVIDENCE / "M5_WHOLE_H1_YEAR_CONTRAST_DATA_20261216_003" / "TERMINAL.json"),
     "sha256": "16862204eda5daaed2a36417ebbc396dedda9f5464f2250d575a099eb8fb52aa"},
    {"path": str(WHOLE_H1_SCI_RECOVERY_BOOT.post_path),
     "sha256": "5d30c7d60e4fcee59fc76e54b4376e4a37384991801153533e4212d83a36c343"},
    WHOLE_H1_YEAR_WARM_NAME.lower(),
)


def whole_h1_year_cold_boot():
    warm = WHOLE_H1_YEAR_WARM_BOOT
    return BootContext(WHOLE_H1_YEAR_COLD_NAME, file_ref(EVIDENCE / warm.name / "TERMINAL.json"),
                       file_ref(warm.post_path), WHOLE_H1_YEAR_COLD_NAME.lower())


WHOLE_H1_YEAR_EARLIER_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_YEAR_EARLIER_20261216_001"
WHOLE_H1_YEAR_REPEAT_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_YEAR_REPEAT_20261216_001"
WHOLE_H1_YEAR_EARLIER_BOOT = BootContext(
    WHOLE_H1_YEAR_EARLIER_NAME,
    {"path": str(EVIDENCE / WHOLE_H1_YEAR_COLD_NAME / "TERMINAL.json"),
     "sha256": "7a26fb0eb708ee8e590f104c005df063554e424553fd8a779dfc5799fe1a715b"},
    {"path": str(EVIDENCE / (WHOLE_H1_YEAR_COLD_NAME + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json"),
     "sha256": "f3b24be8c108feffa9cd017e19498e87696e991828d14426cda7dad6a8e5e2b1"},
    WHOLE_H1_YEAR_EARLIER_NAME.lower(),
)
WHOLE_H1_YEAR_SCI_PREDECESSOR = {WHOLE_H1_YEAR_EARLIER_NAME: WHOLE_H1_YEAR_COLD_NAME,
                                 WHOLE_H1_YEAR_REPEAT_NAME: WHOLE_H1_YEAR_EARLIER_NAME}


def whole_h1_year_earlier_boot():
    return WHOLE_H1_YEAR_EARLIER_BOOT


def whole_h1_year_repeat_boot():
    earlier = WHOLE_H1_YEAR_EARLIER_BOOT
    return BootContext(WHOLE_H1_YEAR_REPEAT_NAME, file_ref(EVIDENCE / earlier.name / "TERMINAL.json"),
                       file_ref(earlier.post_path), WHOLE_H1_YEAR_REPEAT_NAME.lower())


WHOLE_H1_CONFLICT_SCOUT_NAME = "M5_PRICE_FACT_AUX0_WHOLE_H1_CONFLICT_SCOUT_20261216_001"


def whole_h1_conflict_scout_boot():
    prior = whole_h1_year_repeat_boot()
    terminal = {
        "path": str(EVIDENCE / "M5_WHOLE_H1_ADAMW_CONFLICT_20261216_001" / "TERMINAL.json"),
        "sha256": "92d2f7ff2a7c1c786ab2affa5a21970dc9a0547a0e4e3ca6b7b8badb5bf7d136",
    }
    return BootContext(WHOLE_H1_CONFLICT_SCOUT_NAME, terminal, file_ref(prior.post_path),
                       WHOLE_H1_CONFLICT_SCOUT_NAME.lower())


WHOLE_H1_SCI002_READER_NAME = "M5_WHOLE_H1_SCI002_MATCHED_READER_20261216_001"


def whole_h1_sci002_reader_boot():
    terminal = {
        "path": str(EVIDENCE / "M5_WHOLE_H1_SCI002_FROZEN_READER_CAPTURE_20261216_003" / "TERMINAL.json"),
        "sha256": "1b26afb01a43e30e7c50542c6b16a2ef12da9ee2f50fbe2a3d9d525cd030bd60",
    }
    return BootContext(WHOLE_H1_SCI002_READER_NAME, terminal, file_ref(whole_h1_conflict_scout_boot().post_path),
                       WHOLE_H1_SCI002_READER_NAME.lower())


WHOLE_H1_SCI002_READER_SPAN_NAME = "M5_WHOLE_H1_SCI002_READER_SPAN_20261216_001"


def whole_h1_sci002_reader_span_boot():
    terminal = {
        "path": str(EVIDENCE / "M5_WHOLE_H1_SCI002_EXPANDED_READER_CAPTURE_20261216_001" / "TERMINAL.json"),
        "sha256": "d252c3092178da45de19e024cd5ba67947906a29d7773e9699439ae7b06c0535",
    }
    return BootContext(WHOLE_H1_SCI002_READER_SPAN_NAME, terminal,
                       file_ref(whole_h1_sci002_reader_boot().post_path), WHOLE_H1_SCI002_READER_SPAN_NAME.lower())


WHOLE_H1_SCI002_READER_SPAN_RETRY_NAME = "M5_WHOLE_H1_SCI002_READER_SPAN_20261216_002"


def whole_h1_sci002_reader_span_retry_boot():
    terminal = {
        "path": str(EVIDENCE / "M5_WHOLE_H1_SCI002_READER_SPAN_20261216_001" / "TERMINAL.json"),
        "sha256": "4693849ea73d23efdc8ed374b642fd7f3c00f9aba5915f395f7bda4c6c528182",
    }
    return BootContext(
        WHOLE_H1_SCI002_READER_SPAN_RETRY_NAME, terminal,
        file_ref(whole_h1_sci002_reader_span_boot().post_path), WHOLE_H1_SCI002_READER_SPAN_RETRY_NAME.lower(),
    )


WHOLE_FIVE_TF_SIDE_SCOUT_NAME = "M5_PRICE_FACT_AUX0_FIVE_SIDE_SCOUT_20261216_001"


def whole_five_tf_side_scout_boot():
    terminal = {
        "path": str(EVIDENCE / "M5_WHOLE_H1_SCI002_READER_SPAN_20261216_002" / "TERMINAL.json"),
        "sha256": "bddfa332f3145f71544cb8ce98333c8e52cd1a0d5c5800d46ceb0c7dd53b9240",
    }
    return BootContext(WHOLE_FIVE_TF_SIDE_SCOUT_NAME, terminal,
                       file_ref(whole_h1_sci002_reader_span_retry_boot().post_path),
                       WHOLE_FIVE_TF_SIDE_SCOUT_NAME.lower())


WHOLE_FIVE_TF_SIDE_REPLAY_NAME = "M5_PRICE_FACT_AUX0_FIVE_SIDE_REPLAY_20261216_001"


def whole_five_tf_side_replay_boot():
    terminal = {
        "path": str(EVIDENCE / "M5_FIVE_SIDE_PRIOR_LEVEL_20261216_001" / "TERMINAL.json"),
        "sha256": "ea2437b69d36dd61ee472e84a29b39d3c7e2ce3bcc266f2c59205e44692fac9b",
    }
    return BootContext(WHOLE_FIVE_TF_SIDE_REPLAY_NAME, terminal,
                       file_ref(whole_five_tf_side_scout_boot().post_path),
                       WHOLE_FIVE_TF_SIDE_REPLAY_NAME.lower())


FIVE_SIDE_YEAR_EARLIER_NAME = "M5_PRICE_FACT_AUX0_FIVE_SIDE_YEAR_EARLIER_20261217_001"
FIVE_SIDE_YEAR_REPEAT_NAME = "M5_PRICE_FACT_AUX0_FIVE_SIDE_YEAR_REPEAT_20261217_001"
FIVE_SIDE_YEAR_RESUME_NAME = "M5_PRICE_FACT_AUX0_FIVE_SIDE_YEAR_REPEAT_RESUME_20261217_002"
FIVE_SIDE_YEAR_ARMS = {FIVE_SIDE_YEAR_EARLIER_NAME: "earlier", FIVE_SIDE_YEAR_REPEAT_NAME: "repeat",
                      FIVE_SIDE_YEAR_RESUME_NAME: "repeat"}
FIVE_SIDE_YEAR_STOP = {
    "path": str(EVIDENCE / (FIVE_SIDE_YEAR_REPEAT_NAME + "_GUARD_STOP.json")),
    "sha256": "ee7768a5d6fb32fab055bcebb1ce57b70d166b431fae6a7f376aebd60421f83a",
}
FIVE_SIDE_YEAR_STOP_ARCHIVE = {
    "path": str(EVIDENCE / (FIVE_SIDE_YEAR_REPEAT_NAME + "_GUARD_STOP_FINAL.receipt.json")),
    "sha256": "d994ccae31c93f4f70b11b422f307da5a682dc9b783d617d1d949af8ce29224a",
}
FIVE_SIDE_YEAR_PREDECESSOR = {FIVE_SIDE_YEAR_EARLIER_NAME: WHOLE_FIVE_TF_SIDE_REPLAY_NAME,
                              FIVE_SIDE_YEAR_REPEAT_NAME: FIVE_SIDE_YEAR_EARLIER_NAME}


def five_side_year_recovery_refs():
    stop = host.read(FIVE_SIDE_YEAR_STOP)
    archive = host.read(FIVE_SIDE_YEAR_STOP_ARCHIVE)
    manifest = host.read(archive["manifest"])
    old = EVIDENCE / FIVE_SIDE_YEAR_REPEAT_NAME
    plan = host.read(stop["plan"], old.with_name(old.name + "_PLAN.json"))
    claim = host.read(stop["claim"], old / "CLAIM.json")
    receipt = host.read(stop["receipt"], old / "PREFIX001477_RECEIPT.json")
    need(stop["schema_version"] == "gx1_five_side_year_external_guard_stop_v1"
         and stop["status"] == "FAILED_CONSUMED" and stop["exit_code"] == 75
         and stop["reason"] == "telemetry_unavailable" and stop["retained_cursor"] == 1477
         and stop["remaining_invocations"] == claim["remaining_invocations"] == 0
         and stop["relaunch_allowed"] is stop["test_data_used"] is stop["TEST_authorized"] is False
         and stop["worker_terminal_present"] is stop["worker_result_present"] is False
         and plan["name"] == FIVE_SIDE_YEAR_REPEAT_NAME and plan["TEST_authorized"] is False
         and stop["plan"] == claim["plan"] == receipt["plan"] == manifest["plan"] == archive["plan"]
         and stop["active_policy"] == claim["policy"] and plan["reboot"] == stop["boot_proof"]
         and plan["hardware_profile"] == stop["hardware_profile"]
         and stop["guard_log"]["path"] == claim["execution"]["guard_log_path"]
         and receipt["cursor"] == 1477 and receipt["checkpoint"] == stop["checkpoint"]
         and host.typed(stop["checkpoint"]) == old / "PREFIX001477.pt"
         and host.typed(stop["forecast"]) == old / "PREFIX_2025.npz", "FIVE_SIDE_YEAR_EXACT_STOP_AND_PREFIX")
    refs = [FIVE_SIDE_YEAR_STOP, stop["plan"], stop["claim"], stop["receipt"], stop["checkpoint"],
            stop["forecast"], stop["guard_log"], stop["launcher_log"], stop["trainer_stdio_log"],
            stop["active_policy"], stop["SOURCE"], stop["preflight"], stop["boot_proof"], stop["hardware_profile"]]
    members = {item["path"]: item["sha256"] for item in manifest["members"]}
    need(archive["name"] == manifest["name"] == FIVE_SIDE_YEAR_REPEAT_NAME
         and archive["label"] == manifest["label"] == "GUARD_STOP_FINAL"
         and archive["independent_member_readback"] is archive["fsync_file_and_parent"] is True
         and archive["storage_scope"] == "local_3090" and archive["separate_disk"] is False
         and archive["members_verified"] == len(refs) == len(members)
         and members == {ref["path"]: ref["sha256"] for ref in refs}, "FIVE_SIDE_YEAR_AUTHENTIC_GUARD_STOP_ARCHIVE")
    inputs = {key: stop[key] for key in ("plan", "receipt", "checkpoint", "forecast")}
    # The archived policy snapshot is verified above; its working-tree path is mutable.
    archive_only = (inputs["checkpoint"], inputs["forecast"], stop["active_policy"])
    parents = [ref for ref in refs if ref not in archive_only]
    return inputs, [*parents, FIVE_SIDE_YEAR_STOP_ARCHIVE, archive["manifest"]]


def five_side_year_boot(name):
    if name == FIVE_SIDE_YEAR_RESUME_NAME:
        stop = host.read(FIVE_SIDE_YEAR_STOP)
        return BootContext(name, FIVE_SIDE_YEAR_STOP, stop["boot_proof"], name.lower())
    previous = FIVE_SIDE_YEAR_PREDECESSOR[name]
    return BootContext(name, file_ref(EVIDENCE / previous / "TERMINAL.json"),
                       file_ref(EVIDENCE / (previous + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json"), name.lower())


def _whole_h1_context(context):
    return context in (WHOLE_H1_WARM_BOOT, WHOLE_H1_SCI_BOOT, WHOLE_H1_SCI_RECOVERY_BOOT,
                       WHOLE_H1_YEAR_WARM_BOOT, WHOLE_H1_YEAR_EARLIER_BOOT) or (
        context.name == WHOLE_H1_COLD_NAME and context == whole_h1_cold_boot()) or (
        context.name == WHOLE_H1_YEAR_COLD_NAME and context == whole_h1_year_cold_boot()) or (
        context.name == WHOLE_H1_YEAR_REPEAT_NAME and context == whole_h1_year_repeat_boot()) or (
        context.name == WHOLE_H1_CONFLICT_SCOUT_NAME and context == whole_h1_conflict_scout_boot()) or (
        context.name == WHOLE_H1_SCI002_READER_NAME and context == whole_h1_sci002_reader_boot()) or (
        context.name == WHOLE_H1_SCI002_READER_SPAN_NAME and context == whole_h1_sci002_reader_span_boot()) or (
        context.name == WHOLE_H1_SCI002_READER_SPAN_RETRY_NAME and context == whole_h1_sci002_reader_span_retry_boot()) or (
        context.name == WHOLE_FIVE_TF_SIDE_SCOUT_NAME and context == whole_five_tf_side_scout_boot()) or (
        context.name == WHOLE_FIVE_TF_SIDE_REPLAY_NAME and context == whole_five_tf_side_replay_boot()) or (
        context.name in FIVE_SIDE_YEAR_ARMS and context == five_side_year_boot(context.name))


def _whole_h1_scientific_recovery(previous_boot):
    """Bind the consumed SCI001 guard exit, preserving the genuine COLD terminal."""
    context = WHOLE_H1_SCI_RECOVERY_BOOT
    plan_ref = WHOLE_H1_SCI_RECOVERY_PLAN
    stop_ref = WHOLE_H1_SCI_RECOVERY_STOP
    claim_ref = WHOLE_H1_SCI_RECOVERY_CLAIM
    archive_ref = WHOLE_H1_SCI_RECOVERY_FINAL
    plan, stop, claim = (host.read(ref) for ref in (plan_ref, stop_ref, claim_ref))
    need(plan["name"] == previous_boot["name"] == WHOLE_H1_SCI_NAME and plan["role"] == "scientific"
         and plan["source_commit"] == previous_boot["source_commit"]
         and previous_boot["after"]["physical_windows_boot_id"] == WHOLE_H1_SCI_RECOVERY_PREVIOUS_BOOT_ID
         and plan["previous_terminal"] == context.previous_terminal and plan["reboot"] == context.previous_boot,
         "WHOLE_H1_SCI_RECOVERY_BOOT_74_AND_COLD")
    need(stop["schema_version"] == "gx1_whole_h1_scientific_external_guard_stop_v1"
         and stop["status"] == "FAILED_CONSUMED_HARDWARE_GUARD" and stop["outer_exit_code"] == 75
         and stop["plan"] == claim["plan"] == plan_ref and stop["claim"] == claim_ref
         and stop["active_policy"] == claim["policy"] and stop["guard_log"]["path"] == claim["execution"]["guard_log_path"]
         and "event=stop reason=power_draw " in stop["guard_stop_line"]
         and stop["peak_draw_w"] > stop["draw_stop_w"] == 210 and stop["board_limit_w"] == 200
         and stop["child_process_and_cgroup_absent"] is stop["source_unchanged"] is True
         and stop["relaunch_allowed"] is stop["worker_terminal_present"] is stop["worker_result_present"]
         is stop["TEST_authorized"] is False
         and stop["optimizer_updates"] is None and stop["published_checkpoints"] == 0
         and stop["remaining_invocations"] == claim["remaining_invocations"] == 0,
         "WHOLE_H1_SCI_RECOVERY_EXACT_CONSUMED_GUARD_STOP")
    archive = host.read(archive_ref)
    stem = EVIDENCE / (WHOLE_H1_SCI_NAME + "_GUARD_STOP_FINAL")
    manifest = host.read(archive["manifest"], stem.with_suffix(".manifest.json"))
    members = {item["path"]: item["sha256"] for item in manifest["members"]}
    required = (plan_ref, stop_ref, claim_ref, stop["active_policy"], stop["guard_log"],
                stop["launcher_log"], stop["trainer_stdio_log"])
    need(archive["archive"] == host.file_ref(stem.with_suffix(".tar.gz"))
         and archive["name"] == manifest["name"] == WHOLE_H1_SCI_NAME
         and archive["label"] == manifest["label"] == "GUARD_STOP_FINAL"
         and archive["plan"] == manifest["plan"] == plan_ref
         and archive["members_verified"] == len(manifest["members"]) == len(members) == 9
         and archive["storage_scope"] == "local_3090" and archive["separate_disk"] is False
         and archive["independent_member_readback"] is archive["fsync_file_and_parent"] is True
         and all(members.get(ref["path"]) == ref["sha256"] for ref in required),
         "WHOLE_H1_SCI_RECOVERY_EXACT_FAILED_ARCHIVE")
    return {"guard_stop": stop_ref, "archive": archive_ref, "claim": claim_ref}


CENTERED_UP_WARM_BOOT = BootContext(
    "M5_PRICE_FACT_AUX0_CENTERED_UP_WARM_20261215_002",
    {"path": str(EVIDENCE / "M5_PRICE_FACT_AUX0_CENTERED_UP_WARM_20261215_001" / "TERMINAL.json"),
     "sha256": "1324f9ea4936d37c5d2bdd5e044aa57148d6b12a1807d5bdb6ce85359bdce421"},
    {"path": str(EVIDENCE / "M5_PRICE_FACT_AUX0_CENTERED_UP_WARM_20261215_001_PHYSICAL_REBOOT" / "POSTBOOT_PROOF.json"),
     "sha256": "0e9e04f301b140b65adf8f3392d26d39ef7331b1042ba949e84e0ffda01fca3f"},
    "aux0_centered_up_mechanics_warm_002",
)
CENTERED_UP_COLD_NAME = "M5_PRICE_FACT_AUX0_CENTERED_UP_COLD_20261215_002"


def centered_up_cold_boot():
    """Bind the completed WARM process and its physical boot before the COLD reboot."""
    warm = CENTERED_UP_WARM_BOOT
    return BootContext(CENTERED_UP_COLD_NAME, file_ref(EVIDENCE / warm.name / "TERMINAL.json"),
                       file_ref(warm.post_path), "aux0_centered_up_mechanics_cold_002")


def centered_up_scientific_boot():
    from gx1.contracts.native_m5_price_fact_execution_v1 import CENTERED_UP_SCI_NAME

    return BootContext(
        CENTERED_UP_SCI_NAME,
        {"path": str(EVIDENCE / CENTERED_UP_COLD_NAME / "TERMINAL.json"),
         "sha256": "568721dfca21e10e1861b587e37868124743df1a5c9cd4cdff7a7cd6042b1ce1"},
        {"path": str(EVIDENCE / (CENTERED_UP_COLD_NAME + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json"),
         "sha256": "60850f47999c79a7b1bfb25e507d4934ebd4c06ff96db9fc85f68dc424de2419"},
        CENTERED_UP_SCI_NAME.lower(),
    )


def _centered_up_context(context):
    return context == CENTERED_UP_WARM_BOOT or (
        context.name == CENTERED_UP_COLD_NAME and context == centered_up_cold_boot()) or (
        context.name.endswith("_CENTERED_UP_SCI_20261215_001") and context == centered_up_scientific_boot())


def _aux0_defender_context(context):
    if context.name == HISTORICAL_PATH_CHRONO_CALIBRATION_NAME:
        return context == historical_path_chrono_calibration_boot()
    if context.name == HISTORICAL_PATH_LEARNING_NAME:
        return context == historical_path_learning_boot()
    if context.name == HISTORICAL_ALL_TF_NAME:
        return context == historical_all_tf_boot()
    if context.name == HISTORICAL_FOLD_NAME:
        return context == historical_fold_boot()
    return context in (EARLY_DEV_CALIBRATION_BOOT, EARLY_DEV_FIT_REQUALIFIED_BOOT, AUX0_SIDE_READOUT_FIT_BOOT, AUX0_PERSISTENCE_OFFSET_FIT_BOOT,
                       PAIRWISE_UP_FIT_BOOT) or _centered_up_context(context) or _whole_h1_context(context)


PASSAGE_STAGES = ["M5_FIRST_PASSAGE_WARM_20261219_004","M5_FIRST_PASSAGE_COLD_20261219_001","M5_FIRST_PASSAGE_FIT_20261219_001","M5_FIRST_PASSAGE_EXTEND_20261219_002"]
PASSAGE_BASE = "M5_FIRST_PASSAGE_SEQUENCE_FORWARD_20261219_001"


MOMENTUM_STAGES = ["M5_FIRST_PASSAGE_MWARM_20261219_001",
                   "M5_FIRST_PASSAGE_MCOLD_20261219_001",
                   "M5_FIRST_PASSAGE_MFIT_20261219_001"]
EARLY_TERMINAL = {"path": str(EVIDENCE / "M5_FIRST_PASSAGE_EARLY_20261219_001" / "TERMINAL.json"),
                  "sha256": "ee42596a73ec02297f54715e4c576bca045fb253c29c8479d54ddf62f9746e7a"}


def momentum_boot(name):
    index = MOMENTUM_STAGES.index(name)
    prior = MOMENTUM_STAGES[index-1] if index else "M5_FIRST_PASSAGE_EARLY_20261219_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    need(t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["relaunch_allowed"] is t["test_data_used"] is r["test_data_used"] is r["dev_scored"] is False
         and t["source_unchanged"] is r["source_unchanged"] is True and r["plan"] == t["plan"]
         and p["name"] == prior, "MOMENTUM_PREDECESSOR")
    if index:
        previous_boot = p["reboot"]
        need(p["role"] == r["role"] == ("mwarm" if index == 1 else "mcold")
             and r["cursor"] == 36 and r["updates_per_arm"] == (4 if index == 1 else 2)
             and (index == 1 or r["exact_replay"] is True), "MOMENTUM_REPLAY")
    else:
        need(terminal == EARLY_TERMINAL and r["optimizer_updates"] == 0, "FROZEN_EARLY")
        previous_boot = host.read(host.read(p["long_result"])["plan"])["reboot"]
        need(host.read(previous_boot)["after"]["physical_windows_boot_id"]
             == p["metadata"]["runtime"]["physical_windows_boot_id"], "FROZEN_EARLY_BOOT")
    return BootContext(name, terminal, previous_boot, name.lower())


POST_HIT_STAGES = ["M5_FIRST_PASSAGE_PWARM_20261220_001",
                   "M5_FIRST_PASSAGE_PCOLD_20261220_001",
                   "M5_FIRST_PASSAGE_PEPOCH_20261220_001"]
POST_HIT_INITIAL = "M5_FIRST_PASSAGE_POST_HIT_INITIAL_20261220_001"
POST_HIT_TERMINAL = {"path": str(EVIDENCE / POST_HIT_INITIAL / "TERMINAL.json"),
                     "sha256": "fdc10b590da64292e93e1b77063c2dc40fb979a2d4487b54d00617367bbe8e76"}


def post_hit_boot(name):
    index = POST_HIT_STAGES.index(name)
    prior = POST_HIT_STAGES[index-1] if index else POST_HIT_INITIAL
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    need(t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["relaunch_allowed"] is t["test_data_used"] is r["test_data_used"] is r["dev_scored"] is False
         and t["source_unchanged"] is r["source_unchanged"] is True and r["plan"] == t["plan"]
         and p["name"] == prior, "POST_HIT_PREDECESSOR")
    if index == 2:
        need(p["role"] == r["role"] == "pcold" and r["cursor"] == 4
             and r["updates_per_arm"] == 2 and r["optimizer_updates"] == 8
             and r["exact_replay"] and r["rows"] == 455
             and terminal["sha256"] == "be4a9707b555438430ec3b9f78a76797da1afc3a4251a5c303e7615a88d0a274"
             and t["result"]["sha256"] == "57b6d9f40d8df34f1604b65cb07de686106dccc3ab73a8a65dd924b553ff7b1b", "POST_HIT_COLD")
        previous_boot = p["reboot"]
    elif index == 1:
        need(p["role"] == r["role"] == "pwarm" and r["cursor"] == 4
             and r["updates_per_arm"] == 4 and r["optimizer_updates"] == 16
             and p["previous_terminal"] == POST_HIT_TERMINAL, "POST_HIT_WARM")
        previous_boot = p["reboot"]
    else:
        need(terminal == POST_HIT_TERMINAL and r["optimizer_updates"] == 0
             and r["full_train_forward"] and r["model_weights_unchanged"], "POST_HIT_INITIAL")
        previous_boot = host.file_ref(EVIDENCE / (MOMENTUM_STAGES[-1] + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        need(previous_boot["sha256"] == "d0385ae4f4bdb59bcbbdc53e256b30782bfde86f0a9ec97aa4aa15ca7b3b9b96"
             and host.read(previous_boot)["after"]["physical_windows_boot_id"]
             == p["metadata"]["runtime"]["physical_windows_boot_id"], "POST_HIT_BOOT")
    return BootContext(name, terminal, previous_boot, name.lower())


POST_CONTRAST = "M5_FIRST_PASSAGE_PCONTRAST_20261220_001"


def post_contrast_boot():
    prior = "M5_FIRST_PASSAGE_POST_HIT_CONTEXT_20261220_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    previous_boot = host.file_ref(EVIDENCE / (POST_HIT_STAGES[-1] + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
    need(terminal["sha256"] == "12c1fe52d8c97f3c662ed68ba51a2e131d17b6d788c47acff2a5ba7ab8c17d88"
         and t["result"]["sha256"] == "55353913740f0515f4de39a567e2143aa90a67403a2a7a1c9293e2e6c18fac40"
         and t["plan"]["sha256"] == "71de82441057babf3f7e34c292cc5bc603532976456c989c16c404a9da423f3d"
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and r["plan"] == t["plan"] and t["source_unchanged"] and r["optimizer_updates"] == 0
         and not t["test_data_used"] and not r["dev_fit"] and not t["relaunch_allowed"]
         and previous_boot["sha256"] == "757ca1e6b77fd188edf7a67d9bdb98064d8031ffe4a25f8e4ed8673d7b5db791"
         and host.read(previous_boot)["after"]["physical_windows_boot_id"]
         == p["metadata"]["runtime"]["physical_windows_boot_id"], "POST_CONTRAST_PREDECESSOR")
    return BootContext(POST_CONTRAST, terminal, previous_boot, POST_CONTRAST.lower())


RANK_PILOT = "M5_FIRST_PASSAGE_DRPILOT_20261221_003"


def rank_pilot_boot():
    prior = "M5_FIRST_PASSAGE_DRPILOT_20261221_002"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    previous = p["reboot"]
    need(terminal["sha256"] == "8bf55368517c6455d9d71a1d87dffac7f5fc0ef8b56767a644e8b6d474ad14f4"
         and t["plan"]["sha256"] == "670c592e43ed82f7015cae66dfd8723b3411a74e94b94dd994c6883312e8e819"
         and previous["sha256"] == "feb788d7b3b2657e3aaf77c366ba30eeac13f3474183c9c14719a67737ced107"
         and host.read(previous)["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and t["status"] == "ABORTED" and t["exit_code"] == 1 and "result" not in t
         and t["failure"] == "EARLY_DEVELOPMENT_DATA_POST_DIRECT_GRADIENTS"
         and t["remaining_invocations"] == 0 and not t["test_data_used"] and not t["relaunch_allowed"]
         and p["previous_terminal"]["sha256"] == "76ce488f3a2eacdfbbecd435de393f513fe02f6a82e644606515a92d378dd7c5"
         and p["previous_result"]["sha256"] == "f1d1b7c77fbf0b06ab4ac5a954bc30ac7730d78228c7d32fc4914ffdb7344f73",
         "RANK_PILOT_PREDECESSOR")
    root = EVIDENCE / "M5_FIRST_PASSAGE_DRPILOT_20261221_001_PHYSICAL_REBOOT"
    shared = dict(
        dispatch=dict(path=str(root / "DISPATCH.json"),
                      sha256="a938823c92a1739b1d8ec1343dc2f822cdd195483d39cae496d86194aa6f1be6"),
        observation=dict(path=str(root / "BLOCKED_20261221T073402171071Z.json"),
                         sha256="2e127d5a034dcbde06825b139dd822ce4d95240944e5f0512b5d4a5eff5514f4"))
    return BootContext(RANK_PILOT, terminal, previous, RANK_PILOT.lower(), shared)


POST_RESIDUAL = "M5_FIRST_PASSAGE_PRESID_20261221_001"


def residual_boot():
    prior = "M5_FIRST_PASSAGE_POST_HIT_SWAP_20261221_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    previous = host.file_ref(EVIDENCE / (RANK_PILOT + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
    proof = host.read(previous)
    origin = rank_pilot_boot().shared_boot
    need(terminal["sha256"] == "f54e2389911dee0e6ccf68d150a5a0602a912fc78afd1724a9fdf7242e9552c6"
         and t["result"]["sha256"] == "0f321a08c9e040099c20acda53e9bb5be4b1f47ffe56905a291bfae31c6ca4aa"
         and t["plan"]["sha256"] == "5ad4e4fab19911a7bee7866b68212245bfcbfa6b1cf4469cb49ca3d4463bf473"
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and not t["relaunch_allowed"] and t["source_unchanged"] and not t["test_data_used"]
         and previous["sha256"] == "65b229d950b662c0f4f53f2c6fef509a3d7e21ed81259a7d5ccf29570b7a6bfb"
         and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and all(proof["after"][k] == p["metadata"]["runtime"][k]
                 for k in ("physical_windows_boot_id", "wsl_boot_id")), "RESIDUAL_PREDECESSOR")
    return BootContext(POST_RESIDUAL, terminal, previous, POST_RESIDUAL.lower(), origin)


SIGNED_PILOT = "M5_FIRST_PASSAGE_TSPILOT_20261221_001"


def signed_pilot_boot():
    prior = "M5_FIRST_PASSAGE_POST_HIT_TURN_SIDE_20261221_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    previous = host.file_ref(EVIDENCE / (POST_RESIDUAL + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
    proof = host.read(previous)
    origin = rank_pilot_boot().shared_boot
    need(terminal["sha256"] == "10acf6c7d36653dfe2090c3b043a49f2878990098f17f06803f55d6c834b49df"
         and t["result"]["sha256"] == "75aad3ca073bb3dac7ad052926ce7fb95ca39f2bab20387d984e7834d77ff986"
         and t["plan"]["sha256"] == "4f30d8bd9e9c8126c50b8faa0c9ebf1e3f8af4836edf1c634388fd5caf8d208b"
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and not t["relaunch_allowed"] and t["source_unchanged"] and not t["test_data_used"]
         and previous["sha256"] == "c886b38455241d819cfed5dc22f44ae79587b2df37813a46b2f80924df287831"
         and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and all(proof["after"][k] == p["metadata"]["runtime"][k]
                 for k in ("physical_windows_boot_id", "wsl_boot_id")), "SIGNED_PILOT_PREDECESSOR")
    return BootContext(SIGNED_PILOT, terminal, previous, SIGNED_PILOT.lower(), origin)


TEN_STAGES = ["M5_FIRST_PASSAGE_TWARM_20261221_001",
              "M5_FIRST_PASSAGE_TCOLD_20261221_001",
              "M5_FIRST_PASSAGE_TEPOCH_20261221_001"]


def ten_year_boot(name):
    index = TEN_STAGES.index(name)
    prior = TEN_STAGES[index-1] if index else "M5_FIRST_PASSAGE_POST_HIT_TEN_INITIAL_20261221_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    need(t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and not t["relaunch_allowed"] and t["source_unchanged"] and not t["test_data_used"]
         and t["plan"] == r["plan"] and t["claim"] == r["claim"] and p["name"] == prior
         and not r["dev_scored"] and not r["test_data_used"], "TEN_YEAR_PREDECESSOR")
    if index == 0:
        previous = host.file_ref(EVIDENCE / (SIGNED_PILOT + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        need(terminal["sha256"] == "de961cd1bcc3ca15193c3f3b832123567a15f44b0a636ff02b9d90cfdd206d86"
             and previous["sha256"] == "a2b1aa87267d04db683f2d286fa84cf27fa8ac8c22c3a154e4533ad1241e0256"
             and r["optimizer_updates"] == 0 and r["full_train_forward"] and r["model_weights_unchanged"],
             "TEN_YEAR_INITIAL")
    else:
        previous = p["reboot"]
        need(previous == host.file_ref(EVIDENCE / (prior + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
             and r["role"] == ("twarm" if index == 1 else "tcold")
             and r["optimizer_updates"] == (4 if index == 1 else 2)
             and r["cursor"] == 4 and (index != 2 or r["replay_exact"]), "TEN_YEAR_MECHANICS")
    proof = host.read(previous)
    need(proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and all(proof["after"][k] == p["metadata"]["runtime"][k]
                 for k in ("physical_windows_boot_id", "wsl_boot_id")), "TEN_YEAR_BOOT")
    return BootContext(name, terminal, previous, name.lower(), signed_pilot_boot().shared_boot)


TEN_RESUME = "M5_FIRST_PASSAGE_TRESUME_20261221_001"
TEN_STOP = {"path": str(EVIDENCE / TEN_STAGES[2] / "GUARD_STOP.json"),
            "sha256": "7b0396291936df8ad63a58de21b1e8fde6727520587c1be63796a1750b56fcf2"}
TEN_STOP_FINAL = {"path": str(EVIDENCE / (TEN_STAGES[2] + "_GUARD_STOP_FINAL.receipt.json")),
                  "sha256": "920bd708f7dd3d081641ba3daa657ec324c3c3f4863076c512be972acde60139"}


H23_RESUME = "M5_FIRST_PASSAGE_H23S_20261222_001"
H23_STOP = {"path": str(EVIDENCE / "M5_FIRST_PASSAGE_H23R_20261222_001" / "GUARD_STOP.json"),
            "sha256": "488c5279e2e5d223ff326c361f0cdca953086f615aac3a50c970619d72214274"}
H23_STOP_FINAL = {"path": str(EVIDENCE / "M5_FIRST_PASSAGE_H23R_20261222_001_GUARD_STOP_FINAL.receipt.json"),
                  "sha256": "6f95631ab38066370c6ff5ab4ee91aee9a63c6fe2c7155485fe5a60caf2477b9"}


def ten_resume_boot(name=TEN_RESUME):
    need(name in (TEN_RESUME, H23_RESUME), "RESUME_NAME")
    if name == H23_RESUME:
        source, archive, parent, role = H23_STOP, H23_STOP_FINAL, HISTORY23[-1], "h23r"
        cursor, rows = 555, 141980
    else:
        source, archive, parent, role = TEN_STOP, TEN_STOP_FINAL, TEN_STAGES[2], "tepoch"
        cursor, rows = 2494, 637523
    stop = host.read(source, EVIDENCE / parent / "GUARD_STOP.json")
    claim = host.read(stop["claim"], EVIDENCE / parent / "CLAIM.json")
    plan = host.read(stop["plan"], EVIDENCE / (parent + "_PLAN.json"))
    need(stop["status"] == "FAILED_CONSUMED" and stop["exit_code"] == 75
         and stop["reason"] == "telemetry_unavailable" and stop["retained_cursor"] == cursor
         and stop["retained_rows"] == rows and not stop["worker_terminal_present"]
         and not stop["worker_result_present"] and not stop["test_data_used"]
         and not stop["TEST_authorized"] and not stop["relaunch_allowed"]
         and stop["remaining_invocations"] == claim["remaining_invocations"] == 0
         and stop["plan"] == claim["plan"] and stop["active_policy"] == claim["policy"]
         and plan["name"] == parent and plan["role"] == role and plan["reboot"] == stop["boot_proof"]
         and host.read(archive)["plan"] == stop["plan"], "TEN_EXACT_GUARD_STOP")
    return BootContext(name, source, stop["boot_proof"], name.lower(),
                       signed_pilot_boot().shared_boot)


FOLD22 = ["M5_FIRST_PASSAGE_F22W_20261221_001", "M5_FIRST_PASSAGE_F22C_20261221_001",
          "M5_FIRST_PASSAGE_F22R_20261221_001"]


HISTORY22 = ["M5_FIRST_PASSAGE_H22W_20261221_001", "M5_FIRST_PASSAGE_H22C_20261221_001",
             "M5_FIRST_PASSAGE_H22R_20261221_001"]


FOLD23 = ["M5_FIRST_PASSAGE_F23W_20261222_001", "M5_FIRST_PASSAGE_F23C_20261222_001",
          "M5_FIRST_PASSAGE_F23R_20261222_001"]


HISTORY23 = ["M5_FIRST_PASSAGE_H23W_20261222_001", "M5_FIRST_PASSAGE_H23C_20261222_001",
             "M5_FIRST_PASSAGE_H23R_20261222_001"]


FOLD24 = ["M5_FIRST_PASSAGE_F24W_20261222_001", "M5_FIRST_PASSAGE_F24C_20261222_001",
          "M5_FIRST_PASSAGE_F24R_20261222_001"]
HISTORY24 = ["M5_FIRST_PASSAGE_H24W_20261222_001", "M5_FIRST_PASSAGE_H24C_20261222_001",
             "M5_FIRST_PASSAGE_H24R_20261222_001"]


SPREAD = [f"M5_FIRST_PASSAGE_S{year}{phase}_20261223_001"
          for year in (22, 23, 24) for phase in "WCR"]


def spread_boot(name):
    index = SPREAD.index(name)
    prior = SPREAD[index-1] if index else "M5_FIRST_PASSAGE_POST_HIT_SPREAD_INITIAL_20261222_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    need(t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and not t["relaunch_allowed"] and t["source_unchanged"] and not t["test_data_used"]
         and t["plan"] == r["plan"] and t["claim"] == r["claim"] and p["name"] == prior
         and not r["dev_scored"] and not r["test_data_used"] and not r["scaling_authorized"],
         "SPREAD_PREDECESSOR")
    if not index:
        previous = host.file_ref(EVIDENCE / (HREAD + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        need(previous["sha256"] == "8decb90208f0b534cb166284a03ffee2398b10b9cb6e935e560773faad60b0c5"
             and terminal["sha256"] == "d1f7f8208597193abc1d08d25602ab47d0b534ebe62d475b4c2b00f726f0bb04"
             and r["optimizer_updates"] == 0 and r["full_train_forward"] and r["model_weights_unchanged"],
             "SPREAD_INITIAL")
    else:
        previous = host.file_ref(EVIDENCE / (prior + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        step = (index-1) % 3
        count = (276,554,831)[(index-1)//3]
        need(previous == p["reboot"] and r["role"] == p["role"] == prior.split("_")[3].lower()
             and r["optimizer_updates"] == (4,2,count)[step]
             and r["cursor"] == (4,4,count)[step] and r["full_epoch"] is (step==2)
             and r["replay_exact"] is (step==1) and r["trajectory"] == p["trajectory"],
             "SPREAD_STEP")
    proof = host.read(previous)
    need(proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and all(proof["after"][k] == p["metadata"]["runtime"][k] for k in ("physical_windows_boot_id","wsl_boot_id")),
         "SPREAD_BOOT")
    return BootContext(name, terminal, previous, name.lower(), signed_pilot_boot().shared_boot)


def fold22_boot(name):
    history = name in HISTORY22
    stages = next(group for group in (FOLD22, HISTORY22, FOLD23, HISTORY23, FOLD24, HISTORY24) if name in group)
    index = stages.index(name)
    initial = "H22_INITIAL" if history else "PREFIX_INITIAL"
    prior = stages[index-1] if index else ("M5_FIRST_PASSAGE_POST_HIT_F23_INITIAL_20261222_001"
                                           if name in FOLD23 else f"M5_FIRST_PASSAGE_POST_HIT_{initial}_20261221_001")
    if index == 0 and name in HISTORY23:
        prior = F23PC
    if index == 0 and name in HISTORY24:
        prior = F24PC
    if index == 0 and name in FOLD24:
        prior = "M5_FIRST_PASSAGE_POST_HIT_F24_INITIAL_20261222_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    need(t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and not t["relaunch_allowed"] and t["source_unchanged"] and not t["test_data_used"]
         and t["plan"] == r["plan"] and t["claim"] == r["claim"] and p["name"] == prior
         and not r["dev_scored"] and not r["test_data_used"], "FOLD22_PREDECESSOR")
    if index == 0 and name in HISTORY23:
        previous = host.file_ref(EVIDENCE / (prior + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        need(terminal["sha256"] == "ab0f0098d764c59aee29373f7d03787067464283a15bdef342cc4ab6be73ff45"
             and previous == p["reboot"] and previous["sha256"] == "1184e12c71b098d36d6ed995f26e3f20bd8f63d66b2986295a5e58cbc9a1c8e5"
             and r["role"] == "f23pc" and r["optimizer_updates"] == 4
             and r["sequence_updates"] == 0 and r["matched_inputs_unchanged"] and r["rows"] == 141736,
             "H23_PREDECESSOR")
    elif index == 0 and name in HISTORY24:
        previous = host.file_ref(EVIDENCE / (prior + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        need(terminal["sha256"] == "394b2673c439c4004041e3eb7a0c366a55f65ff04d6816c4af5e57b013dfe69d"
             and previous == p["reboot"] and previous["sha256"] == "1796cdb6c7ef538c8e469e72a4e57dfc6d4be5cea7a6e233864f21caf0a98a29"
             and r["role"] == "f24pc" and r["optimizer_updates"] == 4
             and r["sequence_updates"] == 0 and r["matched_inputs_unchanged"] and r["rows"] == 212420,
             "H24_PREDECESSOR")
    elif index == 0 and name in FOLD24:
        previous = host.file_ref(EVIDENCE / (H23_RESUME + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        need(terminal["sha256"] == "8aca47be8fc12f6bd6632f61484888d9ee4561fa6ee09d6d95c458310db50b04"
             and previous["sha256"] == "a8ca52b075e5c41471b07aabfbb18021b61349c376e79f2fea17540905586b0e"
             and r["optimizer_updates"] == 0 and r["full_train_forward"] and r["model_weights_unchanged"]
             and r["native_forwards"] == 3325
             and [sum(v["rows"] for v in r["arms"][key]["years"].values())
                  for key in ("2024_recent", "2024_history")] == [212420, 637523], "F24_INITIAL")
    elif index == 0 and name in FOLD23:
        previous = host.file_ref(EVIDENCE / (HISTORY22[-1] + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        need(terminal["sha256"] == "c0fc78bc51cbd1ddeff69f8dfd97d80f8df9960f466dcb4d51a4c7cb4265833a"
             and previous["sha256"] == "0185cafc6b543f9d0f1e8a6c0f21180c3872bf7aeef93a61b93b161db6f92717"
             and r["optimizer_updates"] == 0 and r["full_train_forward"] and r["model_weights_unchanged"]
             and r["native_forwards"] == 2771
             and sum(v["rows"] for v in r["arms"]["2023_recent"]["years"].values()) == 141736,
             "F23_INITIAL")
    elif index == 0 and history:
        previous = host.file_ref(EVIDENCE / (F22PC + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        need(terminal["sha256"] == "92c257eb4e73c9728638cdcc1375dc371980ec6de193bddd878f039152809eaf"
             and previous["sha256"] == "9c59f45c0059d08247b11a7ce13e2a5158cd52e143dc874ebda93505d0d9fc88"
             and r["optimizer_updates"] == 0 and r["full_train_forward"] and r["model_weights_unchanged"]
             and r["native_forwards"] == 1939 and sum(y["rows"] for y in r["years"].values()) == 495693,
             "H22_INITIAL")
    elif index == 0:
        previous = host.file_ref(EVIDENCE / (TEN_RESUME + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        need(terminal["sha256"] == "c240c169f4304047ca326952a32158d73cc75750137e698a1e4ae622583b1c93"
             and previous["sha256"] == "6fc8a86665381e9143b6bdc6b36c9aaf8f3849193db5db0029ce360eb664aedc"
             and r["optimizer_updates"] == 0 and r["full_train_forward"] and r["model_weights_unchanged"]
             and r["native_forwards"] == 276 and r["years"]["2021"]["rows"] == 70590, "FOLD22_INITIAL")
    else:
        previous = p["reboot"]
        need(previous == host.file_ref(EVIDENCE / (prior + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
             and r["role"] == stages[index-1].split("_")[3].lower()
             and r["optimizer_updates"] == (4 if index == 1 else 2)
             and r["cursor"] == 4 and (index != 2 or r["replay_exact"]), "FOLD22_REPLAY")
    proof = host.read(previous)
    need(proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and all(proof["after"][k] == p["metadata"]["runtime"][k]
                 for k in ("physical_windows_boot_id", "wsl_boot_id")), "FOLD22_BOOT")
    return BootContext(name, terminal, previous, name.lower(), signed_pilot_boot().shared_boot)


F22PC = "M5_FIRST_PASSAGE_F22PC_20261221_001"


F23PC = "M5_FIRST_PASSAGE_F23PC_20261222_001"
F24PC = "M5_FIRST_PASSAGE_F24PC_20261222_001"


def f22pc_boot(name=F22PC):
    need(name in (F22PC, F23PC, F24PC), "FOLD_PC_NAME")
    later = name == F23PC
    prior = ("M5_FIRST_PASSAGE_POST_HIT_F23_SCORE_20261222_001" if later
             else "M5_FIRST_PASSAGE_POST_HIT_F22_SCORE_20261221_001")
    stages = FOLD23 if later else FOLD22
    if name == F24PC:
        prior = "M5_FIRST_PASSAGE_POST_HIT_F24_SCORE_20261222_001"
        stages = FOLD24
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    previous = host.file_ref(EVIDENCE / (stages[-1] + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
    proof = host.read(previous)
    need(terminal["sha256"] == ("1dd76cb714ecb3b71a91eb77386a5fa1c4bd5b1ce38eae84b5f06f0173b9b002" if name == F24PC else
                                    "41647634352083ea03db6727d8fbfb17b091e2e54fd89b003d0bee6290cff1f7" if later else "ef9885563a1819d78798f3a33687b9194790ce8b177d3e9056792b561186acf3")
         and previous["sha256"] == ("2a7f2174468b7f46517db866d98d833df1e820b63bf687adb6921972a164dcbd" if name == F24PC else
                                    "5c6ef9e76f6cdfb77fdb2b2d45f2af7d27502b9dfd0829deb9fd0338af5a5934" if later else "f0387a128d6d426e7e99ad0a30e1fb3267b5a974a1959861ac804bcc6e4327c6")
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and not t["relaunch_allowed"] and t["source_unchanged"] and not t["test_data_used"]
         and t["plan"] == r["plan"] and t["claim"] == r["claim"] and p["name"] == prior
         and not r["dev_scored"] and not r["test_data_used"] and r["optimizer_updates"] == 0
         and r["model_weights_unchanged"] and r["native_forwards"] == (831 if name == F24PC else 554 if later else 276)
         and r["overall"]["rows"] == (212420 if name == F24PC else 141736 if later else 70590)
         and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and all(proof["after"][k] == p["metadata"]["runtime"][k]
                 for k in ("physical_windows_boot_id", "wsl_boot_id")), "F22PC_PREDECESSOR")
    return BootContext(name, terminal, previous, name.lower(), signed_pilot_boot().shared_boot)


HREAD = "M5_FIRST_PASSAGE_HREAD_20261222_001"


def hidden_readout_boot():
    prior = "M5_FIRST_PASSAGE_POST_HIT_CLOCK_LAG_20261222_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    previous = host.file_ref(EVIDENCE / (HISTORY24[-1] + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
    proof = host.read(previous)
    need(terminal["sha256"] == "2b8c31b3065da144f1316e2dc221ccc93f45dcaf6b96723131e8e4828acd0cdc"
         and previous["sha256"] == "225d99bd3c034be2bbd6c956007f7f3844f58f54a9caa519138d172414f700b5"
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and not t["relaunch_allowed"] and t["source_unchanged"] and not t["test_data_used"]
         and t["plan"] == r["plan"] and t["claim"] == r["claim"] and p["name"] == prior
         and not r["dev_scored"] and not r["test_data_used"] and r["optimizer_updates"] == 0
         and r["decision"]["status"] == "FAIL"
         and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and proof["after"] == p["expected_boot"], "HREAD_PREDECESSOR")
    return BootContext(HREAD, terminal, previous, HREAD.lower(), signed_pilot_boot().shared_boot)


SREAD_INITIAL = "M5_FIRST_PASSAGE_SREAD_20261223_001"
SREAD_SOLVER = "M5_FIRST_PASSAGE_SREAD_20261223_002"
SREAD = "M5_FIRST_PASSAGE_SREAD_20261223_003"
OREAD = "M5_FIRST_PASSAGE_OREAD_20261223_001"
DIREAD = "M5_FIRST_PASSAGE_DIREAD_20261223_001"
DIFIT = "M5_FIRST_PASSAGE_DIFIT_20261223_001"
MREAD_INITIAL = "M5_FIRST_PASSAGE_MREAD_20261223_001"
MREAD = "M5_FIRST_PASSAGE_MREAD_20261223_002"
RREAD = "M5_FIRST_PASSAGE_RREAD_20261223_001"
H1READ_INITIAL = "M5_FIRST_PASSAGE_H1READ_20261223_001"
H1READ_SECOND = "M5_FIRST_PASSAGE_H1READ_20261223_002"
H1READ = "M5_FIRST_PASSAGE_H1READ_20261223_003"
H1CAL_001 = "M5_FIRST_PASSAGE_H1CAL_20261223_001"
H1CAL_002 = "M5_FIRST_PASSAGE_H1CAL_20261223_002"
H1CAL_003 = "M5_FIRST_PASSAGE_H1CAL_20261223_003"
H1CAL = "M5_FIRST_PASSAGE_H1CAL_20261223_004"
IREAD = "M5_FIRST_PASSAGE_IREAD_20261225_001"


def state_readout_initial():
    prior = "M5_FIRST_PASSAGE_POST_HIT_ACTIVE_STATE_20261223_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    previous = host.file_ref(EVIDENCE / (SPREAD[-1] + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
    proof = host.read(previous)
    need(terminal["sha256"] == "1c778af07d11b4aaa07caf8ed3ad67347cd5487f279c1f782c1dd59971c422eb"
         and previous["sha256"] == "db57450f4727c1473efb2b35fb340294efec90b9baa2c278e4dcbfd62f58c6a0"
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and not t["relaunch_allowed"] and t["source_unchanged"] and not t["test_data_used"]
         and t["plan"] == r["plan"] and t["claim"] == r["claim"] and p["name"] == prior
         and not r["dev_scored"] and not r["test_data_used"] and r["optimizer_updates"] == 0
         and r["decision"]["status"] == "UP_EXCESS_PERSISTS"
         and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and proof["after"] == p["expected_boot"], "SREAD_PREDECESSOR")
    return BootContext(SREAD_INITIAL, terminal, previous, SREAD_INITIAL.lower(), signed_pilot_boot().shared_boot)


def state_readout_boot():
    first = state_readout_initial()
    parent = _consumed_readout(first, SREAD_SOLVER, 4, "EARLY_DEVELOPMENT_DATA_RESIDUAL_CONVERGENCE",
                               "f2feb09ae73e55d3759cf64fdec7c053bfa95555bf8149df649df8064d28204b",
                               "ade5ecfa36c0522f8e71d3144bb8bee140a2025e33f1f32cca895a283f232c62")
    return _consumed_readout(parent, SREAD, 12, "FULL_DIRECTION_STUDY_DIRECTION_PATH_NPZ_ARRAY_NAME",
                             "9b51df7485061fbdb227e6f0b7e09dfcb1bb4658a9864811ca883f6b81794f1f",
                             "ee943d34b7c7721d197b3b56cab53bbe143b7c410c613d8afafda7df8f2b801c")


def _consumed_readout(parent, name, steps, error, term_sha, plan_sha):
    terminal = host.file_ref(EVIDENCE / parent.name / "TERMINAL.json")
    t = host.read(terminal)
    previous = host.file_ref(parent.post_path)
    plan = host.read(t["plan"], EVIDENCE / (parent.name + "_PLAN.json"))
    proof = host.read(previous)
    need(terminal["sha256"] == term_sha
         and t["status"] == "ABORTED" and t["exit_code"] == 1 and "result" not in t
         and t["remaining_invocations"] == 0 and not t["relaunch_allowed"] and not t["test_data_used"]
         and t["failure"] == error
         and t["plan"]["sha256"] == plan_sha
         and plan["name"] == parent.name and plan["previous_terminal"] == parent.previous_terminal
         and plan["reboot"] == previous and plan["updates_per_arm"] == steps
         and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and proof["after"] == host.read(parent.previous_boot)["after"], "SREAD_SOLVER_PREDECESSOR")
    return BootContext(name, terminal, previous, name.lower(), parent.shared_boot)


def oriented_readout_boot():
    parent = state_readout_boot()
    terminal = host.file_ref(EVIDENCE / parent.name / "TERMINAL.json")
    t = host.read(terminal)
    previous = host.file_ref(parent.post_path)
    p = host.read(t["plan"], EVIDENCE / (parent.name + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / parent.name / "RESULT.json")
    proof = host.read(previous)
    need(terminal["sha256"] == "d787cba190353cda77ae8d38b1d8cff6851c2b0b3ba96af8501dd9ce8eab1433"
         and t["result"]["sha256"] == "65d6a399d6298ec88e72d2ac3baaef3f6ebf5711791e995ad60561bfeab1c763"
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["source_unchanged"] and not t["relaunch_allowed"] and not t["test_data_used"]
         and p["name"] == parent.name and p["previous_terminal"] == parent.previous_terminal
         and t["plan"] == r["plan"] and t["claim"] == r["claim"] and r["source_unchanged"]
         and not r["dev_scored"] and not r["test_data_used"] and not r["sequence_updates"]
         and r["optimizer_updates"] == 540 and r["decision"]["status"] == "FAIL"
         and previous == p["reboot"] and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and proof["after"] == host.read(parent.previous_boot)["after"], "OREAD_PREDECESSOR")
    return BootContext(OREAD, terminal, previous, OREAD.lower(), parent.shared_boot)


def direct_di_boot():
    parent = oriented_readout_boot()
    prior = "M5_FIRST_PASSAGE_POST_HIT_SIDE_PRIOR_20261223_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    previous = host.file_ref(parent.post_path)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    proof = host.read(previous)
    need(terminal["sha256"] == "63f609cec91571138b575f9827cc4b902b8d114b3f4ebbae38ae7eaee198cbe3"
         and t["result"]["sha256"] == "aac62ed78eb888dece841634d609b9849931f31d82e5f347ef8117dc7ac79fc2"
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["source_unchanged"] and not t["relaunch_allowed"] and not t["test_data_used"]
         and p["name"] == prior and p["parent_terminal"] == host.file_ref(EVIDENCE / parent.name / "TERMINAL.json")
         and t["plan"] == r["plan"] and t["claim"] == r["claim"] and r["source_unchanged"]
         and not r["dev_scored"] and not r["test_data_used"] and not r["optimizer_updates"]
         and r["decision"] == {"control": "FAIL", "trial": "FAIL"}
         and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and proof["after"] == p["expected_boot"], "DIREAD_PREDECESSOR")
    return BootContext(DIREAD, terminal, previous, DIREAD.lower(), parent.shared_boot)


def price_di_boot():
    parent = direct_di_boot()
    prior = "M5_FIRST_PASSAGE_POST_HIT_DI_CLOSE_20261223_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    previous = host.file_ref(parent.post_path)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    proof = host.read(previous)
    need(terminal["sha256"] == "bfb110e3cb97464e84e7eb4d158be167f24e47dc0ce3b93bcaed82b0a6cca4fa"
         and t["result"]["sha256"] == "9451fbb0be44c580aeb287f3ba8785617f4c0a7e067d75526d04b072672ca50a"
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["source_unchanged"] and not t["relaunch_allowed"] and not t["test_data_used"]
         and p["name"] == prior and p["parent_terminal"] == host.file_ref(EVIDENCE / parent.name / "TERMINAL.json")
         and t["plan"] == r["plan"] and t["claim"] == r["claim"] and r["source_unchanged"]
         and not r["dev_scored"] and not r["test_data_used"] and not r["optimizer_updates"]
         and r["decision"]["status"] == "FAIL" and r["matched_inputs_unchanged"]
         and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and proof["after"] == p["expected_boot"], "DIFIT_PREDECESSOR")
    return BootContext(DIFIT, terminal, previous, DIFIT.lower(), parent.shared_boot)


def move_readout_boot():
    parent = price_di_boot()
    prior = "M5_FIRST_PASSAGE_POST_HIT_MOVE_RANK_20261223_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    previous = host.file_ref(parent.post_path)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    proof = host.read(previous)
    need(terminal["sha256"] == "93b7e0164f73ed26386f0738a32ad7b5022d9bb4d34d0c70f16228dfb16528e6"
         and t["result"]["sha256"] == "82b58200e4d889b76b76e48e5bff372bbb113b163e57c7d09f9b21892dab0933"
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["source_unchanged"] and not t["relaunch_allowed"] and not t["test_data_used"]
         and p["name"] == prior and t["plan"] == r["plan"] and t["claim"] == r["claim"]
         and r["source_unchanged"] and not r["dev_scored"] and not r["test_data_used"]
         and r["decision"]["status"] == "FAIL" and r["optimizer_updates"] == 0
         and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and proof["after"] == p["expected_boot"], "MREAD_PREDECESSOR")
    first = BootContext(MREAD_INITIAL, terminal, previous, MREAD_INITIAL.lower(), parent.shared_boot)
    return _consumed_readout(first, MREAD, 12, "FULL_DIRECTION_STUDY_DIRECTION_PATH_NPZ_ARRAY_NAME",
                             "79031e6b030464fd683226b4610e05e8899d2d26ad9231f3ae6b3cb4f16cb9b4",
                             "d4f149470f21f2f8a73c771f8396a720cb93a22f832f6455e5c0008ee5c34e88")


def rolling_readout_boot():
    parent = move_readout_boot()
    prior = "M5_FIRST_PASSAGE_POST_HIT_ROLLING_HOUR_20261223_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    previous = host.file_ref(parent.post_path)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    proof = host.read(previous)
    need(terminal["sha256"] == "1516766253d2fb648a21d0601e87cf158c87c8387d0408ea2da34d4765ec44fe"
         and t["result"]["sha256"] == "5e2747d1b552edc2dba17c850c4f347657e1aa11ae36d83931aaea63f176a8ad"
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["source_unchanged"] and not t["relaunch_allowed"] and not t["test_data_used"]
         and p["name"] == prior and t["plan"] == r["plan"] and t["claim"] == r["claim"]
         and r["source_unchanged"] and not r["dev_scored"] and not r["test_data_used"]
         and r["decision"]["status"] == "TARGET_ONLY" and r["optimizer_updates"] == 0
         and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and proof["after"] == p["expected_boot"], "RREAD_PREDECESSOR")
    return BootContext(RREAD, terminal, previous, RREAD.lower(), parent.shared_boot)


FRESH = ["M5_FIRST_PASSAGE_FRESHW_20261223_001", "M5_FIRST_PASSAGE_FRESHC_20261223_001"]
H1_FRESH = ["M5_FIRST_PASSAGE_H1FRESHW_20261223_001", "M5_FIRST_PASSAGE_H1FRESHC_20261223_001"]
H1_FRESH_FIT = ["M5_FIRST_PASSAGE_H1FRESH23R_20261223_001", "M5_FIRST_PASSAGE_H1FRESH24R_20261223_001"]
H1_TOUCH = ["M5_FIRST_PASSAGE_H1TOUCHW_20261224_001", "M5_FIRST_PASSAGE_H1TOUCHC_20261224_001"]
H1_TOUCH_FIT = ["M5_FIRST_PASSAGE_H1TOUCH23R_20261224_001", "M5_FIRST_PASSAGE_H1TOUCH24R_20261224_001"]
H1_TOUCH_COLD_SHA256 = "ddc6f33c1789f7afe7e0fe5a76503030df4d3c15c0375febedb24368c6030e59"
H1_T75 = ["M5_FIRST_PASSAGE_H1T75W_20261224_001", "M5_FIRST_PASSAGE_H1T75C_20261224_001"]
H1_T75_FIT = ["M5_FIRST_PASSAGE_H1T7523R_20261224_001", "M5_FIRST_PASSAGE_H1T7524R_20261224_001"]
H1_T75_INITIAL_SHA256 = "81d1c699c329b1d4d5692b99475fcac950ebf26eef32feaaf9333b75b12f1b22"
H1_T75_COLD_SHA256 = "804b802244b2d778acd24db9a5060f185dcf921cebde660739f501073fedd0e4"
H1_T75_EQUAL = ["M5_FIRST_PASSAGE_H1T75EQW_20261224_001", "M5_FIRST_PASSAGE_H1T75EQC_20261224_001"]
H1_T75_EQUAL_FIT = ["M5_FIRST_PASSAGE_H1T75EQ23R_20261224_001", "M5_FIRST_PASSAGE_H1T75EQ24R_20261224_001"]
H1_T75_EQUAL_INITIAL_SHA256 = "108cb791f94a5dab6005cf63c579139a19d882197d5d2e7cad6deacc6dd405d7"
H1_T75_EQUAL_COLD_SHA256 = "b55c0645db27e400d2b9dd70e06000b9901b1ce0f15903053d7a41504d9ff52f"
H1_T75_EQUAL_CLOCK = dict(
    path=str(EVIDENCE / "M5_FIRST_PASSAGE_POST_HIT_H1_T75_EQUAL_INITIAL_20261224_001_HOST_20261224T135802197715Z.json"),
    sha256="684252fb8608ff1ab185a6180937d15706699cc16118989edbfe8205d19e9fb0",
)
H1_T75_FIRST = ["M5_FIRST_PASSAGE_H1T75FW_20261224_001", "M5_FIRST_PASSAGE_H1T75FC_20261224_001"]
H1_T75_FIRST_FIT = ["M5_FIRST_PASSAGE_H1T75F23R_20261224_001", "M5_FIRST_PASSAGE_H1T75F24R_20261224_001"]
H1_T75_FIRST_INITIAL_SHA256 = "a154fc046d8a8d6212ce44d3a333bb220b80980bc845b7b2d55e7a7056f72fd2"
H1_T75_FIRST_COLD_SHA256 = "8eb18dc262a2a302588aa9a22ce0d1fb4ed3038afe36641f359ede43711013d2"
H1_T75_FIRST_CLOCK = dict(
    path=str(EVIDENCE / "M5_FIRST_PASSAGE_POST_HIT_H1_T75_FIRST_INITIAL_20261224_001_HOST_20261224T215211817243Z.json"),
    sha256="a1b78f7314d825859ee0a887c8db391ceae76fa73ba8b40eb955f3a1fa886fad",
)
FRESH_FIT = ["M5_FIRST_PASSAGE_FRESH23R_20261223_001", "M5_FIRST_PASSAGE_FRESH24R_20261223_001"]
FRESH_STAGES = (
    FRESH + FRESH_FIT + H1_FRESH + H1_FRESH_FIT + H1_TOUCH + H1_TOUCH_FIT
    + H1_T75 + H1_T75_FIT + H1_T75_EQUAL + H1_T75_EQUAL_FIT + H1_T75_FIRST + H1_T75_FIRST_FIT
)
_T75_CLOCKS = {
    IREAD: H1_T75_FIRST_CLOCK,
    **dict.fromkeys(H1_T75_EQUAL + H1_T75_EQUAL_FIT, H1_T75_EQUAL_CLOCK),
    **dict.fromkeys(H1_T75_FIRST + H1_T75_FIRST_FIT, H1_T75_FIRST_CLOCK),
}


def fresh_boot(name):
    first = name in H1_T75_FIRST + H1_T75_FIRST_FIT
    equal = name in H1_T75_EQUAL + H1_T75_EQUAL_FIT
    t75 = name in H1_T75 + H1_T75_FIT
    touch = name in H1_TOUCH + H1_TOUCH_FIT
    h1 = name in H1_FRESH + H1_FRESH_FIT
    if first:
        stages = H1_T75_FIRST + H1_T75_FIRST_FIT
        initial = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_FIRST_INITIAL_20261224_001"
    elif equal:
        stages = H1_T75_EQUAL + H1_T75_EQUAL_FIT
        initial = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_EQUAL_INITIAL_20261224_001"
    elif t75:
        stages = H1_T75 + H1_T75_FIT
        initial = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_INITIAL_20261224_001"
    elif touch:
        stages = H1_TOUCH + H1_TOUCH_FIT
        initial = "M5_FIRST_PASSAGE_POST_HIT_H1_TOUCH_INITIAL_20261224_001"
    else:
        stages = H1_FRESH + H1_FRESH_FIT if h1 else FRESH + FRESH_FIT
        initial = "M5_FIRST_PASSAGE_POST_HIT_H1_INITIAL_20261223_001" if h1 else "M5_FIRST_PASSAGE_POST_HIT_FRESH_INITIAL_20261223_001"
    index = stages.index(name)
    prior = stages[index - 1] if index else initial
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    if first:
        origin = fresh_boot(prior if index else H1_T75_EQUAL_FIT[-1])
    elif equal:
        origin = fresh_boot(prior if index else H1_T75_FIT[-1])
    elif t75:
        origin = fresh_boot(prior if index else H1_TOUCH_FIT[0])
    else:
        origin = fresh_boot(H1_FRESH_FIT[-1]) if touch else h1_calibration_boot() if h1 else rolling_readout_boot()
    need(t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and not t["relaunch_allowed"] and t["source_unchanged"] and not t["test_data_used"]
         and p["name"] == prior and t["plan"] == r["plan"] and t["claim"] == r["claim"]
         and r["source_unchanged"] and not r["dev_scored"] and not r["test_data_used"] and not r["scaling_authorized"],
         "FRESH_PREDECESSOR")
    if not index:
        previous = host.file_ref(origin.post_path)
        boot_hash, initial_hash = (
            ("02811f6abc01cd6954dd806763b169fb28e4f3f8a43a64f0b88e094447ebf431", H1_T75_FIRST_INITIAL_SHA256)
            if first else
            ("f1c8203a9a1907b0931098e4f36d9170a65898c89c5cc90691af259e7e1ae1ed", H1_T75_EQUAL_INITIAL_SHA256)
            if equal else
            ("d8ba05da26e4c18342dd021eccf5c47dc8bd3bdc01a93f576603b0addff5de86", H1_T75_INITIAL_SHA256)
            if t75 else
            ("ae5d3f05b3acb83e9d6e48d859ce09ef15c0527828f05cdb43e829f719187beb",
             "0af0727bd6952916724bb26fc6a99fd9a7b8c4844203f261e52a6ca52b086122")
            if touch else
            ("bb913c6621494d7018b9235bb8160a29cfbabfff1f73aa3bc7db4d213a79b45f",
             "20a225f5d7d6021ae0827caa34fc841f852fe24c5218d65731a12b39dae0fd61")
            if h1 else
            ("54ede0bcf7ccc0e6e41de50bc8b5bed303f6d1d914c61ae693216bc73fd09dfb",
             "262b8b3194b6acf3d68156ef8205c15502d7e87febaec7ff5c55a84c4790ded6")
        )
        need(previous["sha256"] == boot_hash and terminal["sha256"] == initial_hash
             and r["native_forwards"] == 1664 and r["optimizer_updates"] == 0
             and r["full_train_forward"] and r["model_weights_unchanged"] and r["rng_unchanged"], "FRESH_INITIAL")
    else:
        previous = host.file_ref(EVIDENCE / (prior + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        role = prior.split("_")[3].lower()
        steps, total, files = ((4, 24, 3), (2, 12, 0), (830, 1660, 3))[index - 1]
        need(previous == p["reboot"] and r["role"] == p["role"] == role
             and r["optimizer_updates"] == total and r["updates_per_arm"] == steps
             and r["cursor"] == (830 if index == 3 else 4)
             and r["full_epoch"] is (index == 3) and r["replay_exact"] is (index == 2)
             and r["trajectory"] == p["trajectory"]
             and set(r["outputs"]) == set(p["output_names"]) and len(r["outputs"]) == files, "FRESH_STAGE")
        if index == 2:
            expected = (
                H1_T75_FIRST_COLD_SHA256 if first else
                H1_T75_EQUAL_COLD_SHA256 if equal else
                H1_T75_COLD_SHA256 if t75 else
                H1_TOUCH_COLD_SHA256 if touch else
                "dc007b2c1036672ccd6299027f9125ea0eb526e7b11d8dd31f6bd47020333332"
                if h1 else "2d23a0227a2947aaae926420a4879257d471a74a1e098822eff6c14e8b88150b"
            )
            need(expected is not None and terminal["sha256"] == expected, "FRESH_COLD")
    proof = host.read(previous)
    status = "PASS_NEW_PHYSICAL_BOOT_QUALIFIED" if t75 and index == 1 else "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
    need(proof["status"] == status
         and all(proof["after"][k] == p["metadata"]["runtime"][k] for k in ("physical_windows_boot_id", "wsl_boot_id")),
         "FRESH_BOOT")
    prior_plan = p
    if (equal or first) and not index:
        # The frozen initial is the training parent. The preceding fit proves the shared boot.
        last_hash = ("3ac2c655d9bc6fcd31263a094aaa2ff303598ce7897f6492457a19630bcaebe3" if first else
                     "6bfd5022b2be26bcbbf228b0a94c64f1142c804b511b8c297c49f69885105bdc")
        last = host.read(dict(path=str(EVIDENCE / origin.name / "TERMINAL.json"), sha256=last_hash))
        prior_plan = host.read(last["plan"], EVIDENCE / (origin.name + "_PLAN.json"))
        need(last["status"] == "COMPLETE" and last["exit_code"] == last["remaining_invocations"] == 0
             and not last["relaunch_allowed"] and last["source_unchanged"] and not last["test_data_used"]
             and prior_plan["name"] == origin.name and prior_plan["reboot"] == previous
             and proof["after"]["physical_windows_boot_id"] == 114
             and origin.shared_boot["observation"]["sha256"]
             == "e489ba899c34bb6cdee432d0ad85e29cbe1e09f42d4f53408992a1b80a6b0176",
             "T75_FIRST_ORIGIN" if first else "T75_EQUAL_ORIGIN")
        if first:
            need(host.read(p["qualification"])["host_observation"] == H1_T75_FIRST_CLOCK
                 and proof["after"] == host.read(H1_T75_FIRST_CLOCK)["boot"], "T75_FIRST_CLOCK")
    shared = _t75_origin(origin, prior_plan, previous, proof) if t75 or equal or first else origin.shared_boot
    return BootContext(name, terminal, previous, name.lower(), shared)


def _t75_shared_identity(name, original):
    """Require exact agreement across the two logged clock steps on boot 114."""
    if name not in _T75_CLOCKS:
        return original
    # Kernel-General 12, record 25433, followed by records 25650 and 25653.
    # Windows reports LastBootUpTime at microsecond precision after both changes.
    after = host.read(_T75_CLOCKS[name])["boot"]
    ticks = (230482266 - 240490908) + (230504325 - 230482266)
    start = host.utc(original["windows_boot_utc"])
    need(original["physical_windows_boot_id"] == 114 and original["event_record_id"] == 25433
         and original["windows_boot_utc"] == "2026-12-24T06:17:20.500000+00:00"
         and after == dict(original, windows_boot_utc=(start + timedelta(microseconds=ticks // 10)).isoformat()),
         "T75_FIRST_CLOCK_IDENTITY" if name in H1_T75_FIRST + H1_T75_FIRST_FIT else "T75_EQUAL_CLOCK_IDENTITY")
    return after


def _t75_origin(origin, plan, previous, proof):
    """Reboot once after the guarded stop. Only the new WARM can anchor later stages."""
    need(proof["name"] == origin.name, "T75_BOOT_STAGE")
    if origin.name == H1_TOUCH_FIT[0]:
        stop = host.read(dict(path=str(EVIDENCE / origin.name / "GUARD_STOP.json"),
                              sha256="1aeb9ca2f99dfc1267cb583bbe34e18aa4632d1ee57ebf9f22eb1ed75ab74049"))
        need(stop["status"] == "FAILED_CONSUMED" and stop["exit_code"] == 75
             and stop["reason"] == "telemetry_unavailable" and stop["boot_proof"] == previous
             and not stop["worker_terminal_present"] and not stop["worker_result_present"]
             and stop["remaining_invocations"] == 0 and not stop["relaunch_allowed"]
             and not stop["test_data_used"] and not stop["TEST_authorized"], "T75_GUARD_STOP")
        return None
    need(plan["previous_terminal"] == origin.previous_terminal, "T75_PARENT")
    shared = origin.shared_boot
    if origin.name == H1_T75[0]:
        scope = host.read(proof["scope"], origin.scope_path)
        need(origin.shared_boot is None and scope["physical_reboot_authorized"] is True
             and scope["previous_terminal"] == origin.previous_terminal
             and scope["previous_boot"] == origin.previous_boot
             and host.advances(host.read(origin.previous_boot)["after"], proof["after"]), "T75_NEW_BOOT")
        shared = dict(observation=host.file_ref(origin.post_path), dispatch=host.file_ref(origin.dispatch_path))
    expected = _t75_shared_identity(origin.name, host.read(shared["observation"])["after"])
    need(proof["dispatch"] == shared["dispatch"] and proof["after"] == expected,
         "T75_WARM_BOOT")
    return shared


def h1_readout_boot():
    origin = fresh_boot(FRESH_FIT[-1])
    prior = "M5_FIRST_PASSAGE_POST_HIT_FRESH_SCALE_20261223_001"
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / prior / "RESULT.json")
    previous = host.file_ref(origin.post_path)
    proof = host.read(previous)
    need(terminal["sha256"] == "7b28b869a5e3b322c291846c13561b54c84fa6dbf5c0e7f77f8decc1d1e523a5"
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["source_unchanged"] and not t["relaunch_allowed"] and not t["test_data_used"]
         and p["name"] == prior and t["plan"] == r["plan"] and t["claim"] == r["claim"]
         and r["source_unchanged"] and not r["dev_scored"] and not r["test_data_used"]
         and not r["training_authorized"] and not r["scaling_authorized"]
         and r["decision"]["status"] == "GEOMETRY_ONLY" and r["decision"]["ranking"] == "FAIL"
         and r["model_forwards"] == r["optimizer_updates"] == 0
         and previous["sha256"] == "75ee99f4478a82483b0ec729d7e55518e3937bdecc7145c3fbe6295c5db48269"
         and proof["name"] == origin.name and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and proof["after"] == p["expected_boot"], "H1READ_PREDECESSOR")
    first = BootContext(H1READ_INITIAL, terminal, previous, H1READ_INITIAL.lower(), origin.shared_boot)
    second = _consumed_readout(first, H1READ_SECOND, 12, "EARLY_DEVELOPMENT_DATA_RREAD_SUPPORT",
                               "f411a699ea153ce189146e8f620fb0f01f6a7ca006de6371fec5e133ce5a58bb",
                               "1d98553c87fbd20a8baefbe5d5bd9e69192d7d52c6b0f2a4e1df2a603130bab6")
    return _consumed_readout(second, H1READ, 12, "EARLY_DEVELOPMENT_DATA_RESIDUAL_DESCENT",
                             "79b804611b8b6787ddb48744258e91aa4635c12e5da8a177af446e076571bc1c",
                             "aeef9d93f3a8d015667a6fb6b7700f4011934018fc637eb62d7eab0158e61501")


def _h1_calibration_stage(parent, name, role, steps, updates, term_sha, result_sha):
    terminal = host.file_ref(EVIDENCE / parent.name / "TERMINAL.json")
    t = host.read(terminal)
    previous = host.file_ref(parent.post_path)
    p = host.read(t["plan"], EVIDENCE / (parent.name + "_PLAN.json"))
    r = host.read(t["result"], EVIDENCE / parent.name / "RESULT.json")
    proof = host.read(previous)
    need(terminal["sha256"] == term_sha
         and t["result"]["sha256"] == result_sha
         and t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["source_unchanged"] and not t["relaunch_allowed"] and not t["test_data_used"]
         and p["name"] == parent.name and p["previous_terminal"] == parent.previous_terminal
         and t["plan"] == r["plan"] and t["claim"] == r["claim"] and r["source_unchanged"]
         and not r["dev_scored"] and not r["test_data_used"] and not r["sequence_updates"]
         and r["native_forwards"] == 0 and not r["full_epoch"] and r["matched_inputs_unchanged"]
         and p["role"] == r["role"] == role and p["updates_per_arm"] == r["updates_per_arm"] == steps
         and r["optimizer_updates"] == updates and r["decision"]["status"] == "FAIL" and not r["scaling_authorized"]
         and previous == p["reboot"] and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and proof["after"] == host.read(parent.previous_boot)["after"], "H1CAL_PREDECESSOR")
    return BootContext(name, terminal, previous, name.lower(), parent.shared_boot)


def h1_calibration_boot():
    first = _h1_calibration_stage(
        h1_readout_boot(), H1CAL_001, "h1read", 12, 288,
        "7dfb7a9804900e8f71a6a830ed0bd1c1fc47b60028f7c66662111b4e7f146166",
        "6896420b235f50235ce3ed125c5635fcef2223ba43a7d64357f40d8032ac7124",
    )
    second = _h1_calibration_stage(
        first, H1CAL_002, "h1cal", 1, 6,
        "8054a6ecbe7ba727d3162c1658f1d2ea1eabfa98d2693761a409f6c2790a840a",
        "39bfa6bd9ea6a8e35abdc22195336b1937c3549b16d79fb7ddc9d3cd05b4d0fa",
    )
    third = _h1_calibration_stage(
        second, H1CAL_003, "h1cal", 2, 12,
        "dcda84cefacb1b441b7c2024fda8046f4d759bb63c54a7f4992dd553d696c09c",
        "38528354c4b23ffa7de3426e2f95bd9c1b1fefe0a87d9998ef2a3aa5b5484c3f",
    )
    return _h1_calibration_stage(
        third, H1CAL, "h1cal", 12, 72,
        "da683ab5378ab67d087d2bc3a94a4b27e015c2ee88b18b3cfcd0b63a7ac62998",
        "bd895b8c27c73e2f4681595c7bf3a34de80048070000b357ef603c5a37628340",
    )


def indicator_readout_boot():
    origin = fresh_boot(H1_T75_FIRST_FIT[-1])
    prior = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_FIRST_SCORE_20261225_001"
    terminal = dict(path=str(EVIDENCE / prior / "TERMINAL.json"),
                    sha256="3f6c8313586385059138c45f7843065434bc3c24b020f69e56080b9fd0c9f2e8")
    t = host.read(terminal)
    p = host.read(t["plan"], EVIDENCE / (prior + "_PLAN.json"))
    previous = host.file_ref(origin.post_path)
    proof = host.read(previous)
    need(t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["source_unchanged"] and not t["relaunch_allowed"] and not t["test_data_used"]
         and p["name"] == prior and p["parent_plan"] == host.read(p["parent_terminal"])["plan"]
         and host.read(p["parent_plan"])["reboot"] == previous
         and proof["name"] == origin.name and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and proof["after"] == p["expected_boot"] and proof["dispatch"] == origin.shared_boot["dispatch"],
         "IREAD_PREDECESSOR")
    return BootContext(IREAD, terminal, previous, IREAD.lower(), origin.shared_boot)


IRECHECK = "M5_FIRST_PASSAGE_POST_HIT_IRECHECK_20261225_001"
IRECHECK_PARENT = dict(path=str(EVIDENCE / "M5_FIRST_PASSAGE_POST_HIT_IREAD_SIGN_20261225_001" / "TERMINAL.json"),
                       sha256="0c5d14d9698d03337df1ac117cd230f5bbe63a238a78715bdd9fc7f390d6a1e1")


def irecheck_boot():
    t = host.read(IRECHECK_PARENT)
    p = host.read(t["plan"], EVIDENCE / "M5_FIRST_PASSAGE_POST_HIT_IREAD_SIGN_20261225_001_PLAN.json")
    parent = host.read(p["parent_terminal"], EVIDENCE / IREAD / "TERMINAL.json")
    source = host.read(p["parent_plan"], EVIDENCE / (IREAD + "_PLAN.json"))
    previous = source["reboot"]
    proof = host.read(previous, EVIDENCE / (IREAD + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
    need(t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["source_unchanged"] and not t["test_data_used"] and not t["relaunch_allowed"]
         and p["parent_plan"] == parent["plan"] and proof["name"] == source["name"] == IREAD
         and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
         and p["expected_boot"] == proof["after"] and not proof["TEST_authorized"]
         and proof["after"]["physical_windows_boot_id"] == 114, "IRECHECK_PREDECESSOR")
    return BootContext(IRECHECK, IRECHECK_PARENT, previous, IRECHECK.lower())


RFIT = "M5_FIRST_PASSAGE_RFIT_20261225_003"
RFIT_STOP = dict(path=str(EVIDENCE / "M5_FIRST_PASSAGE_RFIT_20261225_001" / "TERMINAL.json"),
                 sha256="48f34e99d62db72bd0022a8075c936ff33dcad78b51660732030f809382e9e82")
RFIT_PARENT = dict(path=str(EVIDENCE / "M5_FIRST_PASSAGE_POST_HIT_HIT_LAG_20261225_001" / "TERMINAL.json"),
                   sha256="e65a1b401bb6660d2d1d8d0d0a25163a108deac53c71d3a317ecee0a51e17401")


def recheck_fit_boot():
    origin = irecheck_boot()
    t = host.read(RFIT_PARENT)
    p = host.read(t["plan"], EVIDENCE / "M5_FIRST_PASSAGE_POST_HIT_HIT_LAG_20261225_001_PLAN.json")
    previous = host.file_ref(origin.post_path)
    proof = host.read(previous)
    dispatch = host.file_ref(origin.dispatch_path)
    need(t["status"] == "COMPLETE" and t["exit_code"] == t["remaining_invocations"] == 0
         and t["source_unchanged"] and not t["test_data_used"] and not t["relaunch_allowed"]
         and p["reboot"] == previous and p["expected_boot"] == proof["after"]
         and proof["status"] == "PASS_NEW_PHYSICAL_BOOT_QUALIFIED" and proof["name"] == IRECHECK
         and proof["dispatch"] == dispatch and proof["after"]["physical_windows_boot_id"] == 115
         and not proof["TEST_authorized"], "RFIT_PREDECESSOR")
    failed = host.read(RFIT_STOP)
    need(failed["status"] == "ABORTED" and failed["exit_code"] == 1 and failed["remaining_invocations"] == 0
         and not failed["relaunch_allowed"] and not failed["test_data_used"]
         and failed["failure"] == "EARLY_DEVELOPMENT_DATA_RFIT_CONTROL_FIRST"
         and failed["plan"]["sha256"] == "53330153634b9ecc05cf33e86f8403ebef139068275527103df4a7f72f62150e"
         and host.read(failed["plan"])["previous_terminal"] == RFIT_PARENT
         and "result" not in failed, "RFIT_CONTROL_STOP")
    stopped = host.read(dict(path=str(EVIDENCE / "M5_FIRST_PASSAGE_RFIT_20261225_002" / "TERMINAL.json"),
                             sha256="0a3665ac63ebb2e7b311494911d6fbab77187db203d783b83573d1c9d7f848d9"))
    need(stopped["status"] == "ABORTED" and stopped["exit_code"] == 1 and stopped["remaining_invocations"] == 0
         and not stopped["test_data_used"] and not stopped["relaunch_allowed"] and "result" not in stopped
         and stopped["failure"] == "FULL_DIRECTION_STUDY_DIRECTION_PATH_NPZ_ARRAY_NAME"
         and host.read(stopped["plan"])["previous_terminal"] == RFIT_STOP, "RFIT_ARCHIVE_STOP")
    parent = dict(path=str(EVIDENCE / "M5_FIRST_PASSAGE_POST_HIT_HYBRID_T_20261225_001" / "TERMINAL.json"),
                  sha256="9acb35084345a492f6a58d06ee27c7d29f66dcd3392c860d97f61c45d4f44366")
    done = host.read(parent)
    need(done["status"] == "COMPLETE" and done["exit_code"] == done["remaining_invocations"] == 0
         and done["source_unchanged"] and not done["relaunch_allowed"] and not done["test_data_used"], "RFIT_PARENT")
    return BootContext(RFIT, parent, previous, RFIT.lower(), dict(observation=previous, dispatch=dispatch))


HYBRID = {key: f"M5_FIRST_PASSAGE_{key.upper()}_20261225_001" for key in (
    "hyinit", "hywarm", "hycold", "hyt1", "hys0", "hys", "hymr", "hyhydra", "hyr",
    "hyfixed", "hyconst", "hyregime", "hyreport",
)}


MATCHED = {key: f"M5_FIRST_PASSAGE_{key.upper()}_20261225_001" for key in (
    "mxinit", "mxwarm", "mxcold", "mxend", "mxpool", "mxlong", "mxtwo",
    "mxmr", "mxhd", "mxgate", "mxbias", "mxscore",
)}
MATCHED_PARENT = "M5_FIRST_PASSAGE_POST_HIT_HYBRID_CHECK_20261225_001"


FAIR = {key: f"M5_FIRST_PASSAGE_{key.upper()}_20261225_001" for key in (
    "fxaudit", "fxinit", "fxwarm", "fxcold", "fxorig", "fxcompact", "fxzero",
    "fxpool", "fxlong", "fxmtf", "fxmr", "fxhd", "fxr", "fxraw",
    "fxsplus", "fxzplus", "fxmrplus", "fxhdplus", "fxrplus", "fxmarket", "fxprobe", "fxscore",
)}
FAIR_PARENT = MATCHED["mxscore"]
FAIR_PROBE_STOP = FAIR["fxprobe"]
FAIR["fxprobe"] = "M5_FIRST_PASSAGE_FXPROBE_20261225_002"
FAIR_PROBE_SHA = "b435934176ef27aef05ae07b56e2ecbfa9a9333a7766bef61f9c5dde72db1029"
FAIR_INIT_STOP = FAIR["fxinit"]
FAIR["fxinit"] = "M5_FIRST_PASSAGE_FXINIT_20261225_002"
FAIR_INIT_SHA = "d5288137b37ca9214f5e42b2ae8e2ae013cbb54c2d8e34e50847b2251c522348"
FAIR_AUDIT_STOP = FAIR["fxaudit"]
FAIR["fxaudit"] = "M5_FIRST_PASSAGE_FXAUDIT_20261225_003"
FAIR_AUDIT_SHA = "2fa35d7c66b534bb1153a47418f50eb589ce3f9e7fa7a0fec004fdda5ebee638"


VOL = {key: f"M5_FIRST_PASSAGE_{key.upper()}_20261226_001" for key in (
    "vwhole", "vparts", "vpath", "vscore",
)}
VOL_PARENT = FAIR["fxscore"]
VOL_SHA = "61bd10feed4e91de7dee8f2e0ae75554dd8e7443cccc8a58c1934609b5b9397b"


def passage_boot(name):
    if name in VOL.values():
        q = host.read(host.file_ref(EVIDENCE / (name + "_SOURCE_QUALIFICATION.json")))
        prior = [VOL_PARENT, *VOL.values()]
        expected = prior[prior.index(name)-1]
        terminal = host.read(q["parent"], EVIDENCE / expected / "TERMINAL.json")
        need(q["name"] == name and q["parent_name"] == expected and terminal["status"] == "COMPLETE"
             and terminal["remaining_invocations"] == terminal["exit_code"] == 0 and terminal["source_unchanged"]
             and not terminal["relaunch_allowed"] and not terminal["test_data_used"], "VOL_BOUND_PARENT")
        plan = host.read(terminal["plan"], EVIDENCE / (expected + "_PLAN.json"))
        if expected == VOL_PARENT:
            proof = host.read(plan["reboot"])
            need(q["parent"]["sha256"] == VOL_SHA and plan["expected_boot"] == proof["after"]
                 and proof["name"] == expected and proof["status"] == "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"
                 and proof["after"]["physical_windows_boot_id"] == 115 and not proof["TEST_authorized"],
                 "VOL_ANCHOR")
            return BootContext(name, q["parent"], plan["reboot"], name.lower())
        origin = passage_boot(VOL["vwhole"])
        previous = host.file_ref(origin.post_path)
        proof = host.read(previous)
        dispatch = host.file_ref(origin.dispatch_path)
        need(proof["name"] == origin.name and proof["status"] == "PASS_NEW_PHYSICAL_BOOT_QUALIFIED"
             and proof["dispatch"] == dispatch and proof["after"] == plan["expected_boot"]
             and not proof["TEST_authorized"], "VOL_SHARED")
        return BootContext(name, q["parent"], previous, name.lower(), dict(observation=previous, dispatch=dispatch))

    if name in HYBRID.values() or name in MATCHED.values() or name in FAIR.values():
        qr = host.file_ref(EVIDENCE / (name + "_SOURCE_QUALIFICATION.json"))
        q = host.read(qr)
        prior = [MATCHED_PARENT, *MATCHED.values()] if name in MATCHED.values() else [RFIT, *HYBRID.values()]
        if name in FAIR.values():
            prior = [FAIR_PARENT, *FAIR.values()]
        expected = prior[prior.index(name)-1]
        terminal = host.read(q["parent"], EVIDENCE / expected / "TERMINAL.json")
        need(q["name"] == name and q["parent_name"] == expected and terminal["status"] == "COMPLETE"
             and terminal["remaining_invocations"] == terminal["exit_code"] == 0 and terminal["source_unchanged"]
             and not terminal["relaunch_allowed"] and not terminal["test_data_used"], "HYBRID_BOUND_PARENT")
        anchor = recheck_fit_boot()
        previous = q["parent"]
        if name in (FAIR["fxaudit"], FAIR["fxprobe"]):
            audit = name == FAIR["fxaudit"]
            failed_name = FAIR_AUDIT_STOP if audit else FAIR_PROBE_STOP
            failed_sha = FAIR_AUDIT_SHA if audit else FAIR_PROBE_SHA
            reason = "'day_mature_ns'" if audit else "NATIVE_M5_FEATURE_BATCH_ROWS"
            previous = q["stopped"]
            stopped = host.read(previous, EVIDENCE / failed_name / "TERMINAL.json")
            need(previous["sha256"] == failed_sha and stopped["status"] == "ABORTED"
                 and stopped["failure"] == reason and stopped["exit_code"] == 1
                 and not stopped["remaining_invocations"] and not stopped["test_data_used"]
                 and not stopped["relaunch_allowed"] and "result" not in stopped
                 and host.read(stopped["plan"])["previous_terminal"] == q["parent"], "FAIR_STOP_BOUND")
        if name == FAIR["fxinit"]:
            previous = q["stopped"]
            stopped = host.read(previous, EVIDENCE / FAIR_INIT_STOP / "GUARD_STOP.json")
            need(previous["sha256"] == FAIR_INIT_SHA and stopped["name"] == FAIR_INIT_STOP
                 and stopped["status"] == "FAILED_CONSUMED" and stopped["exit_code"] == 75
                 and stopped["reason"] == "telemetry_unavailable" and stopped["source_unchanged"]
                 and not any(stopped[k] for k in ("worker_result_present", "worker_terminal_present",
                             "optimizer_updates", "remaining_invocations", "test_data_used", "relaunch_allowed"))
                 and host.read(stopped["plan"])["previous_terminal"] == q["parent"], "FAIR_INIT_STOP_BOUND")
        return BootContext(name, previous, anchor.previous_boot, name.lower(), anchor.shared_boot)

    if name == RFIT:
        return recheck_fit_boot()
    if name == IRECHECK:
        return irecheck_boot()
    if name == IREAD:
        return indicator_readout_boot()
    if name == H1CAL:
        return h1_calibration_boot()
    if name == H1READ:
        return h1_readout_boot()
    if name in FRESH_STAGES:
        return fresh_boot(name)
    if name == RREAD:
        return rolling_readout_boot()
    if name == MREAD:
        return move_readout_boot()
    if name == DIFIT:
        return price_di_boot()
    if name == DIREAD:
        return direct_di_boot()
    if name == OREAD:
        return oriented_readout_boot()
    if name in SPREAD:
        return spread_boot(name)
    if name == SREAD:
        return state_readout_boot()
    if name == HREAD:
        return hidden_readout_boot()
    if name in (F22PC, F23PC, F24PC):
        return f22pc_boot(name)
    if name in FOLD22 + HISTORY22 + FOLD23 + HISTORY23 + FOLD24 + HISTORY24:
        return fold22_boot(name)
    if name in (TEN_RESUME, H23_RESUME):
        return ten_resume_boot(name)
    if name in TEN_STAGES:
        return ten_year_boot(name)
    if name == SIGNED_PILOT:
        return signed_pilot_boot()
    if name == POST_RESIDUAL:
        return residual_boot()
    if name == RANK_PILOT:
        return rank_pilot_boot()
    if name == POST_CONTRAST:
        return post_contrast_boot()
    if name in POST_HIT_STAGES:
        return post_hit_boot(name)
    if name in MOMENTUM_STAGES:
        return momentum_boot(name)
    need(name in PASSAGE_STAGES, "EXACT_PASSAGE_STAGE")
    index = PASSAGE_STAGES.index(name)
    prior = PASSAGE_STAGES[index-1] if index else PASSAGE_BASE
    terminal = host.file_ref(EVIDENCE / prior / "TERMINAL.json")
    record = host.read(terminal)
    need(record["status"] == "COMPLETE" and record["exit_code"] == 0
         and record["remaining_invocations"] == 0 and record["relaunch_allowed"] is False
         and record["test_data_used"] is False and record["source_unchanged"] is True,
         "CLOSED_PASSAGE_PREDECESSOR")
    if index:
        plan = host.read(record["plan"], EVIDENCE / (prior + "_PLAN.json"))
        previous_boot = plan["reboot"]
        post = host.read(previous_boot, EVIDENCE / (prior + "_PHYSICAL_REBOOT") / "POSTBOOT_PROOF.json")
        result = host.read(record["result"], EVIDENCE / prior / "RESULT.json")
        need(plan["name"] == post["name"] == prior and result["plan"] == record["plan"]
             and ((index in (1, 2) and result["cursor"] == 4 and result["updates_per_arm"] == (4 if index == 1 else 2)
                   and (index == 1 or result["exact_replay"] is True))
                  or (index == 3 and result["cursor"] == result["updates_per_arm"] == 32
                      and terminal["sha256"] == "341f515b5e4ed2886cc21786c637d0a1bb54342d4a31f26d513abb1f12a8666b"
                      and result["final_sha256"] == result["checkpoint_sha256"]
                      and result["role"] == "scientific" and result["dev_scored"] is False)),
             "PASSAGE_REQUIRED_REPLAY")
    else:
        need(terminal["sha256"] == "c3d045ba4389fec67435d662be4361c31056800e6e382c41a6bfc1a2665492b8", "FULL_PASSAGE_TERMINAL")
        failed = host.read({"path": str(EVIDENCE / "M5_FIRST_PASSAGE_WARM_20261219_003" / "TERMINAL.json"),
                            "sha256": "051813847983786d56a9a22ca3e9f109ab1ded96574ef09945a6c408950883c6"})
        need(failed["status"] == "ABORTED" and failed["remaining_invocations"] == 0
             and failed["failure"] == "EARLY_DEVELOPMENT_DATA_ALL_SPECIALISTS", "FIRST_PASSAGE_OBSERVER_FAILURE")
        previous_boot = host.read(failed["plan"])["reboot"]
        terminal = host.file_ref(EVIDENCE / "M5_FIRST_PASSAGE_WARM_20261219_003" / "TERMINAL.json")
        need(terminal["sha256"] == "051813847983786d56a9a22ca3e9f109ab1ded96574ef09945a6c408950883c6",
             "EXACT_ABORTED_WARM")
    return BootContext(name, terminal, previous_boot, name.lower())


PASSAGE_CODEX = {"path": str(EVIDENCE / "M5_PASSAGE_CODEX_IDENTITY_26_1215_5372_0.json"),
                 "sha256": "6421215516373ce91197138795bb5070f65721c93412ce5bf300e52641f3299f"}
PASSAGE_PID_OBSERVATION = {
    "path": str(EVIDENCE / "M5_FIRST_PASSAGE_WARM_20261219_002_PHYSICAL_REBOOT" / "BLOCKED_20261219T143220561075Z.json"),
    "sha256": "5a0f2fae238d1743f2a4ac7c08f99534d12a9acbcefd95068220bea45b6449da",
}
PASSAGE_PID_COLLECTOR = EVIDENCE / "gx1_passage_host_inventory_parent_time_20261219.py"
PASSAGE_PID_RECEIPT = EVIDENCE / "M5_PASSAGE_PARENT_TIME_20261219.json"

# AppXSvc only. Keep the complete raw child list. A stale parent PID must
# predate the current service in both CIM snapshots. Unknown times block.
APPX_CHILD_TEST = r"""$appxKids = @($kids | Where-Object {
    $childId = [int]$_
    $childA = $first[$childId]
    $childB = $second[$childId]
    -not ($null -ne $childA -and $null -ne $childB -and
          $childA.Name -cin @('csrss.exe','winlogon.exe') -and $childB.Name -ceq $childA.Name -and
          $childA.ParentProcessId -eq $id -and $childB.ParentProcessId -eq $id -and
          $childA.CreationDate -is [datetime] -and $childB.CreationDate -eq $childA.CreationDate -and
          $p.CreationDate -is [datetime] -and $childA.CreationDate -lt $p.CreationDate)
})"""


def passage_time_identity(*, publish=False):
    from gx1.audit import native_m5_first_passage_codex_identity_261215_v1 as identity
    from gx1.contracts.immutable_event_authority_v1 import _publish_bytes

    parent = identity.require_requalification(PASSAGE_CODEX)["qualified_collector"]
    observation = host.read(PASSAGE_PID_OBSERVATION)["observation"]
    rows = {r["pid"]: r for r in observation["windows"]["processes"]}
    service = rows[1464]
    need(observation["source"] == observation["source_bookend"] == parent
         and service["service_names"] == ["AppXSvc"] and set(service["children"]) == {1480, 1540}
         and all(rows[k]["classification"] == "known_system" and rows[k]["ppid"] == service["pid"]
                 and host.utc(rows[k]["creation_utc"]) < host.utc(service["creation_utc"]) for k in service["children"]),
         "APPX_OBSERVED_STALE_PARENT")
    source = host.typed(parent)
    raw = source.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == parent["sha256"], "PASSAGE_PARENT_SOURCE")
    marker = b" if($appxServices.Count -eq 1 -and $identity"
    need(raw.count(marker) == 1 and raw.count(str(source).encode()) == 1, "EXACT_APPX_SITE")
    line = next(x for x in raw.splitlines() if x.startswith(marker))
    need(line.count(b"$kids.Count -eq 0") == 1, "EXACT_APPX_CHILD_TEST")
    raw = raw.replace(str(source).encode(), str(PASSAGE_PID_COLLECTOR).encode())
    raw = raw.replace(line, b" " + APPX_CHILD_TEST.encode() + b"\n" + line.replace(b"$kids.Count", b"$appxKids.Count"))
    compile(raw, str(PASSAGE_PID_COLLECTOR), "exec", dont_inherit=True)
    record = dict(original_collector=parent, blocked_observation=PASSAGE_PID_OBSERVATION,
                  parent_requalification=PASSAGE_CODEX, training_authority=False,
                  qualified_collector=dict(path=str(PASSAGE_PID_COLLECTOR), sha256=hashlib.sha256(raw).hexdigest()))
    if publish:
        need(all(host.read(host.file_ref(POLICY))[k] is False for k in host.FLAGS), "CLOSED_PASSAGE")
        if not PASSAGE_PID_COLLECTOR.exists():
            _publish_bytes(PASSAGE_PID_COLLECTOR, raw)
        if not PASSAGE_PID_RECEIPT.exists():
            host.publish(PASSAGE_PID_RECEIPT, record)
    receipt = host.file_ref(PASSAGE_PID_RECEIPT)
    need(host.read(receipt) == record and host.file_ref(PASSAGE_PID_COLLECTOR) == record["qualified_collector"],
         "APPX_CHRONOLOGY_RECEIPT")
    return receipt, record


def collector_identity(context):
    if context.name in PASSAGE_STAGES + MOMENTUM_STAGES + POST_HIT_STAGES + TEN_STAGES + FOLD22 + HISTORY22 + FOLD23 + HISTORY23 + FOLD24 + HISTORY24 + SPREAD + FRESH_STAGES + [F22PC, F23PC, F24PC, HREAD, SREAD, OREAD, DIREAD, DIFIT, MREAD, RREAD, H1READ, H1CAL, IREAD, IRECHECK, RFIT, *HYBRID.values(), *MATCHED.values(), *FAIR.values(), *VOL.values(), TEN_RESUME, H23_RESUME, POST_CONTRAST, RANK_PILOT, POST_RESIDUAL, SIGNED_PILOT]:
        need(context == passage_boot(context.name), "PASSAGE_COLLECTOR_CONTEXT")
        return passage_time_identity()
    if _aux0_defender_context(context):
        from gx1.audit import native_m5_aux0_defender_identity_261110_v1 as aux0_defender

        ref = host.file_ref(aux0_defender.RECEIPT_PATH)
        return ref, aux0_defender.require_requalification(ref)
    return CODEX, codex.require_requalification(CODEX)


def build_scope(source_commit, source_qualification, *, context=DEFAULT_BOOT_CONTEXT):
    need(context in (DEFAULT_BOOT_CONTEXT, M5_CONTEXT_BOOT, FIVE_TF_PROBABILITY_BOOT,
                      FIVE_TF_NEWTON_BOOT, FIVE_TF_FEATURE_BOOT, FIVE_TF_FEATURE_WARM_BOOT,
                      FIVE_TF_INTERACTION_BOOT, PROVIDER_D1_ABORTED_BOOT, PROVIDER_D1_BOOT,
                      H4_CALIBRATION_BOOT, FIVE_TF_HISTORY_ORDER_BOOT, FROZEN_SEQUENCE_READOUT_BOOT,
                      D1_PROVIDER_SIDE_CONTRAST_BOOT, H4_STATE_LEVEL_BOOT, TURN_QUIET_REFERENCE_BOOT, TURN_QUIET_READOUT_BOOT,
                      M15_QUIET_OFFSET_BOOT, M15_QUIET_SLOPE_BOOT, M15_QUIET_BLEND_BOOT, M15_QUIET_LEAD_BLEND_BOOT, M15_TURN_HAZARD_LEVEL_BOOT, M15_TURN_CDF_LEVEL_BOOT,
                      M15_QUIET_FULL_LEAD_BOOT, M15_QUIET_NATIVE_LEAD_BOOT, M15_QUIET_NATIVE_AFFINE_BOOT,
                      H4_TURN_NATIVE_LEVEL_BOOT, EARLY_DEV_FIT_BOOT, EARLY_DEV_FIT_REQUALIFIED_BOOT, EARLY_DEV_CALIBRATION_BOOT, AUX0_SIDE_READOUT_FIT_BOOT,
                      AUX0_PERSISTENCE_OFFSET_FIT_BOOT, PAIRWISE_UP_FIT_BOOT)
         or _centered_up_context(context) or _whole_h1_context(context)
         or (context.name in PASSAGE_STAGES + MOMENTUM_STAGES + POST_HIT_STAGES + TEN_STAGES + FOLD22 + HISTORY22 + FOLD23 + HISTORY23 + FOLD24 + HISTORY24 + SPREAD + FRESH_STAGES + [F22PC, F23PC, F24PC, HREAD, SREAD, OREAD, DIREAD, DIFIT, MREAD, RREAD, H1READ, H1CAL, IREAD, IRECHECK, RFIT, *HYBRID.values(), *MATCHED.values(), *FAIR.values(), *VOL.values(), TEN_RESUME, H23_RESUME, POST_CONTRAST, RANK_PILOT, POST_RESIDUAL, SIGNED_PILOT] and context == passage_boot(context.name))
         or (context.name == HISTORICAL_FOLD_NAME and context == historical_fold_boot())
         or (context.name == HISTORICAL_ALL_TF_NAME and context == historical_all_tf_boot())
         or (context.name == HISTORICAL_PATH_LEARNING_NAME and context == historical_path_learning_boot())
         or (context.name == HISTORICAL_PATH_CHRONO_CALIBRATION_NAME and context == historical_path_chrono_calibration_boot()),
         "REGISTERED_BOOT_CONTEXT")
    qualified = host.read(source_qualification, context.qual_path)
    previous = host.read(context.previous_terminal)
    previous_boot = host.read(context.previous_boot)
    previous_complete = previous["status"] == "COMPLETE" and previous["exit_code"] == 0
    provider_scaler_rejected = (
        context == PROVIDER_D1_BOOT and previous["status"] == "FAILED_CONSUMED"
        and previous["exit_code"] == 1 and previous["error_type"] == "ValueError"
        and previous["error"] == "PROVIDER_D1_PROBABILITY_MATURE_BAR_BALANCED_SCALER"
    )
    centered_up_observer_rejected = (
        context == CENTERED_UP_WARM_BOOT and previous["status"] == "FAILED_CONSUMED"
        and previous["exit_code"] == 1 and previous["error_type"] == "RuntimeError"
        and previous["error"] == "PRICE_FACT_FROZEN_DEV_CENTERED_UP_MECHANICS_PRECLIP_ORACLE"
    )
    reader_span_solver_rejected = (
        context.name == WHOLE_H1_SCI002_READER_SPAN_RETRY_NAME
        and context == whole_h1_sci002_reader_span_retry_boot()
        and previous["status"] == "FAILED" and previous["exit_code"] == 1
        and previous["error"] == "RuntimeError('DIRECTION_PROBABILITY_REFERENCE_FIT_WARNING')"
        and "result" not in previous and previous["remaining_invocations"] == 0
        and previous["relaunch_allowed"] is False
    )
    historical_recovery = context.name == HISTORICAL_FOLD_NAME and context == historical_fold_boot()
    if historical_recovery:
        diagnostic = host.read(HISTORICAL_FOLD_DIAGNOSIS)
        need(previous["status"] == "ABORTED" and previous["exit_code"] == 1
             and previous["remaining_invocations"] == 0 and previous["relaunch_allowed"] is False
             and previous["failure"] == "EARLY_DEVELOPMENT_EXACT_FIVE_HEAD_F64_CONVERGENCE"
             and diagnostic["parent_terminal"] == HISTORICAL_FOLD_FAILED
             and diagnostic["solver"]["optimizer_status"] == 2
             and diagnostic["TEST_accessed"] is False, "EXACT_HISTORICAL_SOLVER_RECOVERY")
    five_side_recovery = context.name == FIVE_SIDE_YEAR_RESUME_NAME and context == five_side_year_boot(context.name)
    if five_side_recovery:
        five_side_year_recovery_refs()
    passage_observer_stop = (context.name == PASSAGE_STAGES[0] and context == passage_boot(context.name)
                             and previous["status"] == "ABORTED" and previous["exit_code"] == 1
                             and previous["failure"] == "EARLY_DEVELOPMENT_DATA_ALL_SPECIALISTS"
                             and previous["remaining_invocations"] == 0 and previous["relaunch_allowed"] is False
                             and "result" not in previous)
    need(qualified["source_commit"] == source_commit and len(source_commit) == 40
         and qualified["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
         and qualified["cases_passed"] > 0 and qualified["real_models_or_data_loaded"] is False
         and (previous_complete or (context.name == RFIT and context == recheck_fit_boot())
              or (context.name == FAIR["fxinit"] and context == passage_boot(context.name)
                  and context.previous_terminal["sha256"] == FAIR_INIT_SHA
                  and qualified["stopped"] == context.previous_terminal)
              or (context.name == FAIR["fxprobe"] and context == passage_boot(context.name)
                  and context.previous_terminal["sha256"] == FAIR_PROBE_SHA
                  and qualified["stopped"] == context.previous_terminal)
              or (context.name == FAIR["fxaudit"] and context == passage_boot(context.name)
                  and context.previous_terminal["sha256"] == FAIR_AUDIT_SHA
                  and qualified["stopped"] == context.previous_terminal)
              or (context.name == SREAD and context == state_readout_boot())
              or (context.name == MREAD and context == move_readout_boot())
              or (context.name == RREAD and context == rolling_readout_boot())
              or (context.name == H1READ and context == h1_readout_boot())
              or (context.name == RANK_PILOT and context == rank_pilot_boot())
              or passage_observer_stop or provider_scaler_rejected or centered_up_observer_rejected or reader_span_solver_rejected
              or (context.name in (TEN_RESUME, H23_RESUME) and context == ten_resume_boot(context.name))
              or five_side_recovery or historical_recovery)
         and previous["test_data_used"] is False
         and previous_boot["status"] in ("PASS_NEW_PHYSICAL_BOOT_QUALIFIED", "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED"),
         "QUALIFIED_SOURCE_AND_PREVIOUS_TERMINAL")
    if context.name == WHOLE_H1_YEAR_COLD_NAME:
        need(previous_complete and previous["remaining_invocations"] == 0 and previous["relaunch_allowed"] is False
             and previous["plan"]["path"] == str(EVIDENCE / (WHOLE_H1_YEAR_WARM_NAME + "_PLAN.json"))
             and previous_boot["name"] == WHOLE_H1_YEAR_WARM_NAME, "WHOLE_H1_YEAR_COLD_OWN_COMPLETED_WARM")
    year_predecessors = {**WHOLE_H1_YEAR_SCI_PREDECESSOR, **FIVE_SIDE_YEAR_PREDECESSOR}
    if context.name in year_predecessors:
        prior_name = year_predecessors[context.name]
        prior_plan = host.read(previous["plan"], EVIDENCE / (prior_name + "_PLAN.json"))
        need(previous_complete and previous["remaining_invocations"] == 0 and previous["relaunch_allowed"] is False
             and prior_plan["name"] == previous_boot["name"] == prior_name
             and prior_plan["reboot"] == context.previous_boot, "WHOLE_H1_YEAR_SCI_OWN_COMPLETED_PREDECESSOR")
    recovery = {}
    if context == WHOLE_H1_SCI_RECOVERY_BOOT:
        recovery["recovery_from"] = _whole_h1_scientific_recovery(previous_boot)
    collector_ref, identity = collector_identity(context)
    if context.shared_boot:
        shared_origin(context)
        recovery["shared_boot"] = context.shared_boot
    return {"schema_version": SCHEMA + "_scope", "name": context.name, "source_commit": source_commit,
            "source_qualification": source_qualification, "previous_terminal": context.previous_terminal,
            "previous_boot": context.previous_boot, "codex_requalification": collector_ref,
            "collector": identity["qualified_collector"], "physical_reboot_authorized": context.shared_boot is None,
            "native_training_authority": False, "TEST_authorized": False, **recovery}


def scope_record(scope_ref, source_commit, source_qualification=None, *, context=DEFAULT_BOOT_CONTEXT):
    scope = host.read(scope_ref, context.scope_path)
    qualified = scope["source_qualification"]
    need(source_qualification is None or qualified == source_qualification, "EXACT_SOURCE_QUALIFICATION")
    need(scope == build_scope(source_commit, qualified, context=context), "EXACT_BOOT_SCOPE")
    return scope


def closed_policy(scope_ref, *, context=DEFAULT_BOOT_CONTEXT):
    ref = host.file_ref(POLICY)
    policy = host.read(ref, POLICY)
    work = policy["current_work"]
    node = work["direction_low_adverse_work"]
    state = node[context.policy_key]
    need(all(policy.get(flag) is False for flag in host.FLAGS)
         and all(obj.get(key) is None for obj in (work, node) for key in ("active_plan", "active_stage"))
         and work["latest_terminal"] == context.previous_terminal and state["host_scope"] == scope_ref
         and state.get("training_authorized") is False and state.get("TEST_authorized") is False,
         "SCOPED_IDLE_CLOSED_POLICY")
    if context == WHOLE_H1_SCI_RECOVERY_BOOT:
        key = WHOLE_H1_SCI_BOOT.policy_key
        failed = node[key]
        need(failed == policy[key] and failed["state"] == "FAILED_CONSUMED"
             and failed["plan"] == WHOLE_H1_SCI_RECOVERY_PLAN and failed["claim"] == WHOLE_H1_SCI_RECOVERY_CLAIM
             and failed["guard_stop"] == WHOLE_H1_SCI_RECOVERY_STOP
             and failed["failed_FINAL_receipt"] == WHOLE_H1_SCI_RECOVERY_FINAL
             and failed["postboot_proof"] == context.previous_boot and failed["observed_boot"] == WHOLE_H1_SCI_RECOVERY_PREVIOUS_BOOT_ID
             and all(failed[flag] is False for flag in ("training_authorized", "TEST_authorized", "execution_authorized",
                                                        "scientific_fit_authorized", "research_fit_authorized", "relaunch_allowed"))
             and failed["terminal"] is failed["result"] is None
             and failed["remaining_invocations"] == failed["checkpoint_count"] == 0,
             "WHOLE_H1_SCI_RECOVERY_PREVIOUS_POLICY_CONSUMED")
    return ref


# Registered Windows maintenance identities. The XML must match both the
# inventory and a fresh scheduler query, with no current execution instance.
QUEUED_WINDOWS_MAINTENANCE = {
    (r"\Microsoft\Windows\Device Setup" + "\\", "Metadata Refresh"):
        "4a2ae3f9ada75fc9a80bd10d534b50d01a70be633f1f42ed4dcd67e9c2f0e3af",
    (r"\Microsoft\Windows\DiskDiagnostic" + "\\", "Microsoft-Windows-DiskDiagnosticDataCollector"):
        "97bef9b5a0cdd2698aa6de220944f720d2f32e47c044524240e80c7380be7d96",
    (r"\Microsoft\Windows\RecoveryEnvironment" + "\\", "VerifyWinRE"):
        "3ed732891d5909c96291b4534af99dbafa5fa8f5f947f2ca5b35fe39d43a27b6",
}
TASK_VISIBILITY_PS = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'ADMIN_TASK_INSTANCE_VISIBILITY_REQUIRED'
}
$scheduler = New-Object -ComObject Schedule.Service
$scheduler.Connect()
$rows = @(foreach ($target in $targets) {
    $task = Get-ScheduledTask -TaskPath $target.path -TaskName $target.name
    $reg = $scheduler.GetFolder($target.path.TrimEnd([char]92)).GetTask($target.name)
    $xml = Export-ScheduledTask -TaskPath $task.TaskPath -TaskName $task.TaskName
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $digest = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($xml))).Replace('-', '').ToLowerInvariant()
    } finally { $sha.Dispose() }
    if ($target.name -ceq 'Metadata Refresh') {
        $clsid = '{23C1F3CF-C110-4512-ACA9-7B6174ECE888}'
        $server = Get-Item "Registry::HKEY_CLASSES_ROOT\CLSID\$clsid\InprocServer32"
        $dll = [Environment]::ExpandEnvironmentVariables($server.GetValue(''))
        if ($task.Actions.Count -ne 1 -or $task.Actions[0].ClassId -cne $clsid -or
            $dll -ine "$env:windir\System32\DeviceSetupManagerAPI.dll" -or
            (Get-AuthenticodeSignature -LiteralPath $dll).Status -ne 'Valid' -or
            (Get-FileHash -Algorithm SHA256 -LiteralPath $dll).Hash -cne '76409379A499080D0C4746CC3E54EA59E0A69933A7CD23C06395B2D1813AAA20') {
            throw 'METADATA_REFRESH_IDENTITY_REQUIRED'
        }
    }
    $instances = $reg.GetInstances(0).Count
    $hidden_or_visible = @($scheduler.GetRunningTasks(1) | Where-Object { $_.Path -eq $reg.Path }).Count
    @{
        path = [string]$task.TaskPath; name = [string]$task.TaskName; xml_sha256 = $digest
        state = [string]$task.State; registered_state = [int]$reg.State
        registered_path = [string]$reg.Path
        instances = [int]$instances; running_including_hidden = [int]$hidden_or_visible
    }
})
ConvertTo-Json -InputObject $rows -Compress
"""


def prereboot_queue_targets(blockers, observation):
    """Return exact inactive-maintenance candidates or leave the full list blocking."""
    targets = []
    for row in blockers:
        if not isinstance(row, dict) or row.get("where") != "windows_scheduled_task":
            return []
        key = (row.get("path"), row.get("name"))
        digest = QUEUED_WINDOWS_MAINTENANCE.get(key)
        if (digest is None or row.get("xml_sha256") != digest or row.get("project_reference") is not False
                or row.get("identity_proven") is not True or row.get("state") != "Queued"
                or row.get("running_instances") != [] or {k: v for k, v in row.items() if k != "where"}
                not in observation["windows"]["scheduled_tasks"]):
            return []
        targets.append({"path": key[0], "name": key[1], "xml_sha256": digest})
    if len({(v["path"], v["name"]) for v in targets}) != len(targets):
        return []
    return targets


def verify_queued_maintenance(targets, observed):
    need(type(observed) is list and len(observed) == len(targets), "QUEUE_OBSERVATION_COVERAGE")
    for target, measured in zip(targets, observed):
        need(all(measured.get(k) == v for k, v in target.items())
             and measured.get("registered_path") == target["path"] + target["name"]
             and measured.get("state") == "Queued" and measured.get("registered_state") == 2
             and type(measured.get("instances")) is int and measured["instances"] == 0
             and type(measured.get("running_including_hidden")) is int
             and measured["running_including_hidden"] == 0, "QUEUE_INACTIVE_IDENTITY_REQUIRED")


QUEUE_METHOD = "elevated_Task_Scheduler_COM_GetInstances_and_GetRunningTasks_including_hidden"


def observe_queued_maintenance(targets):
    script = "$targets = ConvertFrom-Json @'\n" + json.dumps(targets) + "\n'@\n" + TASK_VISIBILITY_PS
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    measured = subprocess.run(
        ["/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
         "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True, timeout=30,
    )
    observed = json.loads(measured.stdout, object_pairs_hook=host.json_pairs)
    verify_queued_maintenance(targets, observed)
    return {"method": QUEUE_METHOD,
            "observed_utc": host.stamp(), "tasks": observed}


def observe(collector_ref, scope_ref, *, context=DEFAULT_BOOT_CONTEXT, prereboot=False):
    path = host.typed(collector_ref)
    need(host.file_ref(path) == collector_ref, "EXACT_COLLECTOR_BEFORE")
    call = subprocess.run([sys.executable, "-B", str(path)], cwd=REPO, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=host.MAX_AGE_SECONDS, check=True)
    need(host.file_ref(path) == collector_ref, "EXACT_COLLECTOR_AFTER")
    observation = json.loads(call.stdout, object_pairs_hook=host.json_pairs)
    boot, blockers = host.clear_inventory(observation, collector_ref)
    maintenance = None
    if blockers and blockers == observation["classification"]["unknowns"]:
        targets = prereboot_queue_targets(blockers, observation)
        if targets:
            maintenance = observe_queued_maintenance(targets)
            blockers = []
    if blockers:
        compact = [{k: x[k] for k in ("name", "where", "unclassified_pid", "root_visibility")
                    if k in x} if isinstance(x, dict) else x for x in blockers]
        name = "BLOCKED_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json"
        host.publish(context.host_root / name, {"scope": scope_ref, "boot": boot, "observed_utc": host.stamp(),
                                        "blockers": compact, "observation": observation})
        raise ValueError("H1_LINEAR_HOST_INVENTORY_BLOCKED " + json.dumps(compact))
    require_idle_queue(observation, maintenance)
    return boot, observation, maintenance


def identity(phase, scope_ref, source_commit, *, context=DEFAULT_BOOT_CONTEXT):
    return {"schema_version": SCHEMA + "_" + phase, "name": context.name, "scope": scope_ref,
            "source_commit": source_commit, "native_training_authority": False, "TEST_authorized": False}


def shared_origin(context):
    """Replay the original nonforced dispatch, never reuse the admission or idle check."""
    link = context.shared_boot
    anchor = host.read(link["observation"])
    dispatch = host.read(link["dispatch"])
    scope_ref = dispatch["scope"]
    scope = host.read(scope_ref)
    prior = BootContext(scope["name"], scope["previous_terminal"], scope["previous_boot"],
                        scope["name"].lower())
    need(prior.name != context.name and prior.scope_path == host.typed(scope_ref)
         and host.typed(link["observation"]).parent == prior.host_root
         and anchor["scope"] == scope_ref and dispatch["name"] == scope["name"]
         and scope["physical_reboot_authorized"] is True
         and scope["collector"] == collector_identity(context)[1]["qualified_collector"]
         and host.read(scope["source_qualification"], prior.qual_path)["source_commit"] == scope["source_commit"],
         "SHARED_ORIGINAL_SCOPE")
    proof = records(scope_ref, scope["source_commit"], context=prior)
    after = anchor.get("after", anchor.get("boot"))
    need(proof[2] == link["dispatch"] and proof[3] == dispatch
         and host.advances(proof[1]["boot"], after)
         and host.utc(dispatch["observed_utc"]) < host.utc(after["event_utc"])
         <= host.utc(anchor["observed_utc"]), "SHARED_DISPATCH_IDENTITY")
    extra = [link["observation"], scope_ref, scope["source_qualification"]]
    if context.name in _T75_CLOCKS:
        extra.append(_T75_CLOCKS[context.name])
    return proof, _t75_shared_identity(context.name, after), extra


def require_idle_queue(observation, maintenance):
    unknowns = observation["classification"]["unknowns"]
    if not unknowns:
        need(maintenance is None, "UNEXPECTED_QUEUE_PROOF")
        return
    targets = prereboot_queue_targets(unknowns, observation)
    need(bool(targets) and maintenance is not None and maintenance["method"] == QUEUE_METHOD
         and host.utc(observation["completed_utc"]) <= host.utc(maintenance["observed_utc"]),
         "POST_QUEUE_PROOF")
    verify_queued_maintenance(targets, maintenance["tasks"])


def records(scope_ref, source_commit, *, context=DEFAULT_BOOT_CONTEXT):
    if context.shared_boot:
        return shared_origin(context)[0]
    pre_ref, dispatch_ref = (host.file_ref(p) for p in (context.pre_path, context.dispatch_path))
    pre, dispatch = host.read(pre_ref, context.pre_path), host.read(dispatch_ref, context.dispatch_path)
    intent = host.read(dispatch["intent"], context.intent_path)
    for kind, record in (("pre", pre), ("dispatch", dispatch), ("intent", intent)):
        need(all(record[k] == v for k, v in identity(kind, scope_ref, source_commit, context=context).items()), "EXACT_BOOT_RECORD")
    need(pre["boot"] == intent["before"] == dispatch["before"] and pre["ready"] is True
         and type(dispatch["returncode"]) is int and dispatch["returncode"] == 0
         and all(record["pre_inspection"] == pre_ref and record["command"] == host.COMMAND
                 and record["force"] is record["retry_authorized"] is False for record in (intent, dispatch)),
         "EXACT_NONFORCE_DISPATCH")
    if context == WHOLE_H1_SCI_RECOVERY_BOOT:
        need(pre["boot"]["physical_windows_boot_id"] >= WHOLE_H1_SCI_RECOVERY_PREVIOUS_BOOT_ID,
             "WHOLE_H1_SCI_RECOVERY_NO_BOOT_ROLLBACK")
    return pre_ref, pre, dispatch_ref, dispatch


def boot_phase(phase, scope_ref, source_commit, cap, *, context=DEFAULT_BOOT_CONTEXT):
    scope = scope_record(scope_ref, source_commit, context=context)
    closed_policy(scope_ref, context=context)
    need(phase == "inspect-post" or (scope["physical_reboot_authorized"] is True and context.shared_boot is None),
         "SHARED_NO_REBOOT")
    context.host_root.mkdir(exist_ok=True)
    if phase == "inspect-pre":
        need(not context.pre_path.exists() and not context.intent_path.exists(), "FRESH_PRE_INSPECTION")
        boot, observation, maintenance = observe(scope["collector"], scope_ref, context=context, prereboot=True)
        previous = host.read(scope["previous_boot"])["after"]
        need(boot["physical_windows_boot_id"] >= previous["physical_windows_boot_id"], "NO_BOOT_ROLLBACK")
        host.head_clear(source_commit)
        closed_policy(scope_ref, context=context)
        return host.publish(context.pre_path, {**identity("pre", scope_ref, source_commit, context=context), "boot": boot,
                                      "observation": observation, "ready": True, "observed_utc": host.stamp(),
                                      "nonexecuting_maintenance": maintenance, "capped_execution": cap})
    if phase == "dispatch":
        need(not context.intent_path.exists() and not context.dispatch_path.exists(), "ONE_DISPATCH")
        pre_ref = host.file_ref(context.pre_path)
        pre = host.read(pre_ref, context.pre_path)
        need(all(pre[k] == v for k, v in identity("pre", scope_ref, source_commit, context=context).items())
             and pre["ready"] is True, "BOUND_PRE_INSPECTION")
        boot, observation, maintenance = observe(scope["collector"], scope_ref, context=context, prereboot=True)
        need(boot == pre["boot"] == host.current_live_boot(), "PRE_BOOT_CONFIRMED")
        host.head_clear(source_commit)
        policy_ref = closed_policy(scope_ref, context=context)
        host.fresh(observation["completed_utc"])
        common = {"before": boot, "command": host.COMMAND, "force": False,
                  "retry_authorized": False, "pre_inspection": pre_ref}
        daily = host.reserve_daily_reboot(boot, scope_ref)
        intent_ref = host.publish(context.intent_path, {**identity("intent", scope_ref, source_commit, context=context), **common,
                                  "daily_reservation": daily,
                                  "observed_utc": host.stamp(), "policy": policy_ref, "observation": observation,
                                  "nonexecuting_maintenance": maintenance, "capped_execution": cap})
        call = subprocess.run(host.COMMAND, stdin=subprocess.DEVNULL, capture_output=True, timeout=30, check=False)
        ref = host.publish(context.dispatch_path, {**identity("dispatch", scope_ref, source_commit, context=context), **common,
                           "observed_utc": host.stamp(), "intent": intent_ref, "returncode": call.returncode,
                           "stdout_sha256": hashlib.sha256(call.stdout).hexdigest(),
                           "stderr_sha256": hashlib.sha256(call.stderr).hexdigest()})
        need(call.returncode == 0, "NONFORCE_REBOOT_REJECTED")
        return ref
    need(phase == "inspect-post" and not context.post_path.exists(), "FRESH_POST_INSPECTION")
    pre_ref, pre, dispatch_ref, dispatch = records(scope_ref, source_commit, context=context)
    boot, observation, maintenance = observe(scope["collector"], scope_ref, context=context)
    if context.shared_boot:
        need(boot == shared_origin(context)[1], "SHARED_LIVE_BOOT")
    need(host.advances(pre["boot"], boot) and boot == host.current_live_boot()
         and host.utc(dispatch["observed_utc"]) < host.utc(boot["event_utc"]) <= host.utc(observation["completed_utc"]),
         "NEW_PHYSICAL_WINDOWS_AND_WSL_BOOT")
    host.head_clear(source_commit)
    closed_policy(scope_ref, context=context)
    host.fresh(observation["completed_utc"])
    return host.publish(context.post_path, {**identity("post", scope_ref, source_commit, context=context),
                        "status": "PASS_SHARED_PHYSICAL_BOOT_QUALIFIED" if context.shared_boot
                        else "PASS_NEW_PHYSICAL_BOOT_QUALIFIED", "observed_utc": host.stamp(),
                        "before": pre["boot"], "after": boot, "pre_inspection": pre_ref,
                        "dispatch": dispatch_ref, "observation": observation,
                        "nonexecuting_maintenance": maintenance, "capped_execution": cap})


def require_current_boot(boot_ref, *, source_commit, source_qualification, context=DEFAULT_BOOT_CONTEXT):
    post = host.read(boot_ref, context.post_path)
    scope_ref = post["scope"]
    scope = scope_record(scope_ref, source_commit, source_qualification, context=context)
    pre_ref, pre, dispatch_ref, dispatch = records(scope_ref, source_commit, context=context)
    require_idle_queue(post["observation"], post.get("nonexecuting_maintenance"))
    if context.shared_boot:
        need(post["after"] == shared_origin(context)[1], "SHARED_POST_BOOT")
    need(all(post[k] == v for k, v in identity("post", scope_ref, source_commit, context=context).items())
         and post["status"] == ("PASS_SHARED_PHYSICAL_BOOT_QUALIFIED" if context.shared_boot
                                else "PASS_NEW_PHYSICAL_BOOT_QUALIFIED")
         and post["pre_inspection"] == pre_ref and post["dispatch"] == dispatch_ref
         and post["before"] == pre["boot"] and host.advances(pre["boot"], post["after"])
         and host.utc(dispatch["observed_utc"]) < host.utc(post["after"]["event_utc"]) <= host.utc(post["observed_utc"])
         and post["observation"]["source"] == post["observation"]["source_bookend"] == scope["collector"]
         and post["after"] == host.current_live_boot(), "QUALIFIED_CURRENT_BOOT")
    return post


def boot_archive_refs(boot_ref, *, context=DEFAULT_BOOT_CONTEXT):
    post = host.read(boot_ref, context.post_path)
    scope = host.read(post["scope"], context.scope_path)
    if context.shared_boot:
        records_used, _, extra = shared_origin(context)
        dispatch = records_used[3]
        need(post["dispatch"] == records_used[2], "SHARED_ARCHIVE_DISPATCH")
    else:
        dispatch = host.read(post["dispatch"], context.dispatch_path)
        extra = []
    collector_ref, identity_record = collector_identity(context)
    refs = [boot_ref, post["scope"], post["pre_inspection"], post["dispatch"], dispatch["intent"], collector_ref,
            scope["collector"], identity_record["original_collector"], identity_record["blocked_observation"],
            context.previous_boot, context.previous_terminal, *extra]
    if _aux0_defender_context(context):
        refs.extend((identity_record["parent_requalification"], identity_record["blocked_host_scope"],
                     identity_record["queue_proof"]))
    if context == WHOLE_H1_SCI_RECOVERY_BOOT:
        recovery = _whole_h1_scientific_recovery(host.read(context.previous_boot))
        need(scope["recovery_from"] == recovery, "WHOLE_H1_SCI_RECOVERY_BOOT_ARCHIVE_LINEAGE")
        refs.extend((*recovery.values(), WHOLE_H1_SCI_RECOVERY_PLAN))
    if context.name in WHOLE_H1_YEAR_SCI_PREDECESSOR:
        refs.append(host.read(context.previous_terminal)["plan"])
    return refs


def archive_paths(label):
    need(label in ("SOURCE", "FINAL"), "ARCHIVE_LABEL")
    prefix = EVIDENCE / (NAME + "_" + label)
    return tuple(prefix.with_suffix(ext) for ext in (".tar.gz", ".manifest.json", ".receipt.json"))


def archive_members(label, plan_ref, refs):
    plan = host.read(plan_ref, PLAN_PATH)
    need(plan["name"] == NAME and plan["source_commit"] == host.git("rev-parse", "HEAD"), "ARCHIVE_SOURCE_HEAD")
    paths = [host.typed(ref) for ref in refs]
    members = dict(zip(paths, refs))
    need(len(members) == len(refs) and members.get(PLAN_PATH) == plan_ref, "ARCHIVE_BOUND_MEMBERS")
    allowed = {".py", ".json", ".md", ".yml", ".yaml", ".sh", ".toml", ".ps1", ".log"}
    need(all(((p.is_relative_to(REPO) or p.is_relative_to(EVIDENCE)) and p.suffix in allowed)
             or (label == "FINAL" and p.parent == ROOT and p.suffix == ".npz") for p in paths),
         "ONLY_LOCAL_SOURCE_OR_H1_RESULTS")
    if label == "SOURCE":
        required = [{"path": str(REPO / k), "sha256": h} for k, h in plan["source_owners"].items()]
        required += [plan["source_qualification"], *boot_archive_refs(plan["boot"])]
    else:
        terminal = host.read(members[ROOT / "TERMINAL.json"], ROOT / "TERMINAL.json")
        need(terminal["plan"] == plan_ref and terminal["status"] in ("COMPLETE", "FAILED_CONSUMED")
             and terminal["test_data_used"] is False, "ARCHIVE_EXACT_TERMINAL")
        required = [terminal["claim"]]
        if terminal["status"] == "COMPLETE":
            required.append(terminal["result"])
    need(all(members.get(Path(ref["path"])) == ref for ref in required), "ARCHIVE_REQUIRED_MEMBERS")
    return members


def archive_local(label, plan_ref, refs):
    members = archive_members(label, plan_ref, refs)
    return write_local_archive(NAME, SCHEMA, label, plan_ref, members, archive_paths(label))


def write_local_archive(name, schema, label, plan_ref, members, paths):
    """Publish a local archive after the caller validates the exact member set."""
    target, manifest_path, receipt_path = paths
    need(not any(p.exists() or p.is_symlink() for p in (target, manifest_path, receipt_path)), "FRESH_ARCHIVE")
    inventory = [{**ref, "member": f"files/{i:04d}/{p.name}"} for i, (p, ref) in enumerate(sorted(members.items()))]
    manifest = {"schema_version": schema + "_archive_manifest", "name": name, "label": label,
                "plan": plan_ref, "members": inventory}
    raw = host.encoded(manifest)
    with tempfile.TemporaryDirectory(prefix="gx1-h1-linear-", dir="/tmp") as directory:
        stage = Path(directory) / target.name
        need(stage.parent.stat().st_dev == EVIDENCE.stat().st_dev, "ARCHIVE_SAME_DISK")
        with tarfile.open(stage, "x:gz", compresslevel=1) as bundle:
            header = tarfile.TarInfo("MANIFEST.json")
            header.size = len(raw)
            bundle.addfile(header, io.BytesIO(raw))
            for ref in inventory:
                with open(ref["path"], "rb") as stream:
                    header = tarfile.TarInfo(ref["member"])
                    header.size = os.fstat(stream.fileno()).st_size
                    bundle.addfile(header, stream)
        with stage.open("rb") as stream:
            os.fsync(stream.fileno())
        os.link(stage, target, follow_symlinks=False)
    with target.open("rb") as stream, tarfile.open(fileobj=stream, mode="r:gz") as bundle:
        item = bundle.next()
        need(item is not None and item.name == "MANIFEST.json"
             and bundle.extractfile(item).read() == raw, "ARCHIVE_MANIFEST_READBACK")
        for ref in inventory:
            item = bundle.next()
            need(item is not None and item.name == ref["member"] and item.isfile()
                 and host.digest_stream(bundle.extractfile(item)) == ref["sha256"], "ARCHIVE_MEMBER_READBACK")
        need(bundle.next() is None, "ARCHIVE_EXACT_INVENTORY")
        os.fsync(stream.fileno())
    manifest_ref = host.publish(manifest_path, manifest)
    fd = os.open(EVIDENCE, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return host.publish(receipt_path, {"schema_version": schema + "_archive_receipt",
                        "name": name, "label": label, "plan": plan_ref, "manifest": manifest_ref,
                        "archive": host.file_ref(target), "archive_bytes": target.stat().st_size,
                        "members_verified": len(inventory), "storage_scope": "local_3090",
                        "separate_disk": False, "independent_member_readback": True,
                        "fsync_file_and_parent": True, "observed_utc": host.stamp()})


def require_archive(receipt_ref, plan_ref, label):
    target, manifest_path, receipt_path = archive_paths(label)
    receipt = host.read(receipt_ref, receipt_path)
    manifest = host.read(receipt["manifest"], manifest_path)
    refs = [{"path": x["path"], "sha256": x["sha256"]} for x in manifest["members"]]
    archive_members(label, plan_ref, refs)
    need(all(record["schema_version"] == SCHEMA + "_archive_" + kind and record["name"] == NAME
             and record["label"] == label and record["plan"] == plan_ref
             for record, kind in ((receipt, "receipt"), (manifest, "manifest")))
         and receipt["independent_member_readback"] is receipt["fsync_file_and_parent"] is True
         and receipt["storage_scope"] == "local_3090" and receipt["separate_disk"] is False
         and receipt["members_verified"] == len(refs) and target.stat().st_dev == EVIDENCE.stat().st_dev
         and target.stat().st_size == receipt["archive_bytes"] and host.file_ref(target) == receipt["archive"],
         "AUTHENTIC_LOCAL_ARCHIVE")
    return receipt


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="phase", required=True)
    for phase in ("inspect-pre", "dispatch", "inspect-post"):
        commands.add_parser(phase, allow_abbrev=False).add_argument("--scope-sha256", required=True)
    archive = commands.add_parser("archive", allow_abbrev=False)
    archive.add_argument("label", choices=("SOURCE", "FINAL"))
    archive.add_argument("--plan-sha256", required=True)
    archive.add_argument("--refs-sha256", required=True)
    args = parser.parse_args()
    cap = host.capped()
    source_commit = host.git("rev-parse", "HEAD")
    host.head_clear(source_commit)
    if args.phase == "archive":
        refs_path = EVIDENCE / (NAME + "_" + args.label + "_ARCHIVE_REFS.json")
        refs = host.read({"path": str(refs_path), "sha256": args.refs_sha256}, refs_path)
        plan = {"path": str(PLAN_PATH), "sha256": args.plan_sha256}
        need(set(refs) == {"plan", "label", "refs"} and refs["plan"] == plan and refs["label"] == args.label,
             "EXACT_ARCHIVE_CONFIG")
        ref = archive_local(args.label, plan, refs["refs"])
    else:
        ref = boot_phase(args.phase, {"path": str(SCOPE_PATH), "sha256": args.scope_sha256}, source_commit, cap)
    print(json.dumps(ref, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
