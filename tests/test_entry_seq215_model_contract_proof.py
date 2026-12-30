from pathlib import Path
import subprocess

import pytest

from gx1.contracts.entry_model_native_signal_v1 import (
    model_native_signal_contract_metadata,
    require_model_native_signal_contract,
)
from tests.model_native_signal_support import canonical_model_native_selected_fields


REPO = Path(__file__).resolve().parents[1]


def test_retired_seq215_cannot_satisfy_model_native_signal_contract() -> None:
    contract = model_native_signal_contract_metadata(
        canonical_model_native_selected_fields(
            remainder_prefix="session_regime.retired_seq215_fixture"
        )
    )
    contract["contract_mode"] = "challenger_seq215"
    with pytest.raises(RuntimeError, match="MODEL_NATIVE_SIGNAL_CONTRACT_INVALID"):
        require_model_native_signal_contract(contract, context="RETIRED_SEQ215_TEST")
