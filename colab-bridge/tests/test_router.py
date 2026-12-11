"""Tests for smart multi-account routing, hardware mapping, cooldowns, and failover classification."""

import sys
from types import SimpleNamespace
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from colab_cli.client import Accelerator, ColabRequestError, Shape, TooManyAssignmentsError, Variant

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import (
    AccountAuthError,
    AccountNotFoundError,
    AccountRecord,
    ColabBridgeError,
    CooldownConfig,
    NoEligibleAccountError,
)
from router import (
    HIGH_COST_GPUS,
    AccountRouter,
    classify_error_for_failover,
    compute_cooldown_expiry,
    normalize_hardware,
)


class RouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.router = AccountRouter()
        self.now = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)

    def test_normalize_hardware_and_high_mem(self) -> None:
        label, var, acc, shape = normalize_hardware(gpu="t4", high_mem=True)
        self.assertEqual(label, "T4")
        self.assertEqual(var, Variant.GPU)
        self.assertEqual(acc, Accelerator.T4)
        self.assertEqual(shape, Shape.HIGH_RAM)

        # L4 / G4 / H100 are single-shape accelerators so shape=HIGH_RAM must never be sent
        for single_gpu in ("L4", "G4", "H100"):
            lbl_s, _, _, shp_s = normalize_hardware(gpu=single_gpu, high_mem=True)
            self.assertEqual(lbl_s, single_gpu)
            self.assertIn(shp_s, (None, Shape.STANDARD), f"{single_gpu} must not send Shape.HIGH_RAM")

        # A100 and CPU still honor high_mem=True
        _, _, _, shp_a100 = normalize_hardware(gpu="A100", high_mem=True)
        self.assertEqual(shp_a100, Shape.HIGH_RAM)
        _, _, _, shp_cpu = normalize_hardware(gpu=None, high_mem=True)
        self.assertEqual(shp_cpu, Shape.HIGH_RAM)

    def test_normalize_hardware_accepts_none_cpu_null_aliases(self) -> None:
        for gpu_alias in ("NONE", "none", "CPU", "cpu", "null", "  None  "):
            label, var, acc, _ = normalize_hardware(gpu=gpu_alias)
            self.assertEqual(label, "CPU")
            self.assertEqual(var, Variant.DEFAULT)
            self.assertEqual(acc, Accelerator.NONE)

        label_tpu, var_tpu, acc_tpu, _ = normalize_hardware(tpu="NONE")
        self.assertEqual(label_tpu, "CPU")
        self.assertEqual(var_tpu, Variant.DEFAULT)
        self.assertEqual(acc_tpu, Accelerator.NONE)

        with self.assertRaises(ColabBridgeError) as ctx:
            normalize_hardware(gpu="V100")
        self.assertEqual(ctx.exception.code, "INVALID_HARDWARE_REQUEST")

    def test_pro_first_and_idle_first_routing(self) -> None:
        free_acc = AccountRecord(account="free1", tier="free", ccu_balance=0.0, assignments_count=0)
        pro_busy = AccountRecord(account="pro_busy", tier="pro", ccu_balance=200.0, assignments_count=1)
        pro_idle = AccountRecord(account="pro_idle", tier="pro", ccu_balance=80.0, assignments_count=0)

        ordered = self.router.select_candidates(
            [free_acc, pro_busy, pro_idle],
            hardware_bucket="T4",
            busy_accounts={"pro_busy"},
            policy="pro_first",
            now=self.now,
        )
        self.assertEqual([a.account for a in ordered], ["pro_idle", "free1", "pro_busy"])

    def test_cost_aware_routing_free_t4_and_pro_l4(self) -> None:
        free_acc = AccountRecord(account="free1", tier="free", ccu_balance=0.0, assignments_count=0)
        pro_low = AccountRecord(account="pro_low", tier="pro", ccu_balance=8.0, assignments_count=0)
        pro_healthy = AccountRecord(account="pro_healthy", tier="pro", ccu_balance=120.0, assignments_count=0)

        # Standard T4 / CPU prefers Free to avoid burning Pro CCU
        t4_order = self.router.select_candidates(
            [pro_healthy, pro_low, free_acc],
            hardware_bucket="T4",
            high_mem=False,
            policy="cost_aware",
            pro_low_ccu_threshold=15.0,
            now=self.now,
        )
        self.assertEqual([a.account for a in t4_order], ["free1", "pro_healthy", "pro_low"])

        # L4 or high_mem prefers healthy-CCU Pro over low-CCU Pro and Free
        l4_order = self.router.select_candidates(
            [free_acc, pro_low, pro_healthy],
            hardware_bucket="L4",
            policy="cost_aware",
            pro_low_ccu_threshold=15.0,
            now=self.now,
        )
        self.assertEqual([a.account for a in l4_order], ["pro_healthy", "pro_low", "free1"])

        t4_hm_order = self.router.select_candidates(
            [free_acc, pro_low, pro_healthy],
            hardware_bucket="T4",
            high_mem=True,
            policy="cost_aware",
            pro_low_ccu_threshold=15.0,
            now=self.now,
        )
        self.assertEqual([a.account for a in t4_hm_order], ["pro_healthy", "pro_low", "free1"])

    def test_cooldown_filtering_and_expiry(self) -> None:
        future_exp = (self.now + timedelta(minutes=15)).isoformat()
        past_exp = (self.now - timedelta(minutes=1)).isoformat()

        a1 = AccountRecord(account="a1", tier="pro", cooldowns={"T4": future_exp})
        a2 = AccountRecord(account="a2", tier="free", cooldowns={"T4": past_exp})

        ordered = self.router.select_candidates([a1, a2], hardware_bucket="T4", now=self.now)
        self.assertEqual([a.account for a in ordered], ["a2"])

        # CPU is not blocked by a T4 cooldown (cost_aware puts free a2 first, while a1 remains eligible)
        ordered_cpu = self.router.select_candidates([a1, a2], hardware_bucket="CPU", now=self.now)
        self.assertEqual([a.account for a in ordered_cpu], ["a2", "a1"])

        # When all accounts are in ALL cooldown, raise NoEligibleAccountError with reasons
        a1.cooldowns["ALL"] = future_exp
        a2.cooldowns["ALL"] = future_exp
        with self.assertRaises(NoEligibleAccountError) as ctx:
            self.router.select_candidates([a1, a2], hardware_bucket="CPU", now=self.now)
        self.assertIn("a1", ctx.exception.details["reasons"])
        self.assertIn("a2", ctx.exception.details["reasons"])

    def test_explicit_account_pinned_or_missing(self) -> None:
        a1 = AccountRecord(account="a1", tier="free")
        a2 = AccountRecord(account="a2", tier="pro")
        picked = self.router.select_candidates([a1, a2], explicit_account="a1", now=self.now)
        self.assertEqual([a.account for a in picked], ["a1"])

        with self.assertRaises(AccountNotFoundError):
            self.router.select_candidates([a1, a2], explicit_account="missing", now=self.now)

    def test_error_classification(self) -> None:
        self.assertIn("G4", HIGH_COST_GPUS)
        self.assertEqual(
            classify_error_for_failover(TooManyAssignmentsError("412"), hardware_bucket="T4"),
            ("too_many_assignments", "ALL"),
        )
        self.assertEqual(
            classify_error_for_failover(AccountAuthError("revoked"), hardware_bucket="CPU"),
            ("auth", "ALL"),
        )
        err_403 = ColabRequestError("HTTP 403 Forbidden", None, SimpleNamespace(status_code=403))
        self.assertEqual(
            classify_error_for_failover(err_403, hardware_bucket="T4"),
            ("forbidden_transient", "T4"),
        )
        err_401 = ColabRequestError("HTTP 401 Unauthorized", None, SimpleNamespace(status_code=401))
        self.assertEqual(
            classify_error_for_failover(err_401, hardware_bucket="T4"),
            ("auth", "ALL"),
        )
        exp_403 = compute_cooldown_expiry("forbidden_transient", CooldownConfig(), now=self.now)
        self.assertLessEqual(
            (datetime.fromisoformat(exp_403) - self.now).total_seconds(),
            180.0,
        )

    def test_single_shape_accelerators_ignore_high_mem(self) -> None:
        for gpu in ("G4", "H100", "L4"):
            _, _, _, default_shape = normalize_hardware(gpu=gpu, high_mem=False)
            _, _, _, hm_shape = normalize_hardware(gpu=gpu, high_mem=True)
            self.assertEqual(hm_shape, default_shape, f"{gpu} should ignore high_mem=True")
            self.assertNotEqual(hm_shape, Shape.HIGH_RAM)
        for tpu in ("V5E1", "V6E1"):
            _, _, _, default_shape = normalize_hardware(tpu=tpu, high_mem=False)
            _, _, _, hm_shape = normalize_hardware(tpu=tpu, high_mem=True)
            self.assertEqual(hm_shape, default_shape, f"{tpu} should ignore high_mem=True")
            self.assertNotEqual(hm_shape, Shape.HIGH_RAM)
        for gpu in ("T4", "A100", None):
            _, _, _, hm_shape = normalize_hardware(gpu=gpu, high_mem=True)
            self.assertEqual(hm_shape, Shape.HIGH_RAM)


if __name__ == "__main__":
    unittest.main()
