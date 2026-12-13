"""Checks that need no card: build, encodings, binning, reports and exit codes from saved results."""
import json
import os
import struct
import subprocess
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import gaudi2_tpc_diag as g  # noqa: E402

DATA = os.path.join(ROOT, "tests", "data")
SPARE = os.path.join(DATA, "module1-spare-d3tpc4.json")
HEALTHY = os.path.join(DATA, "healthy.json")


def words(p):
    return list(struct.unpack(f"<{len(p.b) // 4}I", bytes(p.b)))


def test_bundle_is_up_to_date():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "bundle.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_binning_masks():
    assert g.describe_binning(1 << 24)[0] == []
    assert "unused" in g.describe_binning(1 << 24)[1]
    replaced, text = g.describe_binning(1 << 22)
    assert replaced == [22] and "[D3] TPC 4" in text and "spare core" in text
    replaced, text = g.describe_binning(1 << 1 | 1 << 12)
    assert replaced == [1, 12] and "[D3] TPC 5 (the card loses that slot)" in text


def test_addresses():
    assert g.tpc_qm_base(0) == 0x1000_007F_FC00_A000
    assert g.tpc_qm_base(23) == 0x1000_007F_FC00_A000 + 3 * 0x20_0000 + 5 * 0x1_0000
    assert g.tpc_fence2_addr(7) == g.tpc_qm_base(7) + 0x2B8
    assert g.sob_addr(10) == 0x1000_007F_FC10_0000 + 40
    assert [g.TPC_QUEUE_BASE[i // 6] + 4 * (i % 6) for i in (0, 6, 12, 18, 23)] == [20, 60, 96, 132, 152]


def test_packets():
    p = g.Program()
    p.wreg32(0xBD98, 1)
    assert words(p) == [1, 0xBD98 << 8 | 0x1 << 24 | 1 << 31]
    p = g.Program()
    p.regs(0xB5DC, list(range(5)), eb=True)  # unaligned head, one bulk pair... and a tail
    w = words(p)
    assert w[:2] == [0, 0xB5DC << 8 | 0x1 << 24 | 1 << 29 | 1 << 31]
    assert w[2:4] == [2, 0xB5E0 << 8 | 0x2 << 24 | 1 << 31] and w[4:8] == [1, 2, 3, 4]
    p = g.Program()
    p.fence2()
    assert words(p) == [1 | 1 << 16 | 2 << 30, 0x8 << 24 | 1 << 31]
    p = g.Program()
    p.lin_dma(0, 0x1234, 64, memset=True)
    assert words(p) == [64, 0x9 << 24 | 1 << 31 | 1 << 4, 0, 0, 0x1234, 0]


def test_monitor_arm():
    p = g.Program()
    p.arm_wait(5, 4099, 1, g.tpc_fence2_addr(0))
    w = words(p)
    arm = [w[k] for k in range(0, len(w), 4)]  # MSG_LONG values
    assert arm[0] == (4099 >> 11) << 16  # config: sync-object id bits above the 8-bit group
    assert arm[4] == (4099 // 8) & 0xFF | (~(1 << 3) & 0xFF) << 8 | 1 << 17


def test_kernel_and_descriptor():
    k = g.load_kernel(types.SimpleNamespace(kernel_elf=None, compile=False))
    assert k["kind"] == "embedded" and len(k["text"]) > 1000 and k["irf32"] and not k["small_vlm"]
    b = g.Bench.__new__(g.Bench)
    b.kernel, b.code_va, b.out_va, b.done_sob = k, 0x1001_0018_0000_0000, 0x1000_0000_0000_0000, list(range(100, 124))
    d = b.descriptor(7, 2, 17, 65536, 65536, 0x1001_0018_3000_0000, 24 * 65536)
    assert d[0:2] == [0x3000_0000, 0x1001_0018] and d[3] == 7 | 0x1F << 8 | 1 << 16 and d[4:8] == [64, 1, 24 * 65536, 64]
    assert d[g.TPC_SO_WORD] == g.SO_INC1 and d[g.TPC_SO_WORD + 1] == g.sob_addr(107) & 0xFFFFFFFF
    assert d[g.TPC_KERNEL_BASE_WORD : g.TPC_KERNEL_BASE_WORD + 2] == [0, 0x1001_0018]
    assert d[g.TPC_TID_WORD : g.TPC_TID_WORD + 4] == [7, 1, 0, 1]
    assert d[g.TPC_SRF_WORD : g.TPC_SRF_WORD + 4] == [2, 17, 65536, 65536]
    assert d[g.TPC_KERNEL_CONFIG_WORD] == g.KERNEL_CONFIG_BASE | 4 << 2 | g.KERNEL_CONFIG_IRF32


def load(path):
    with open(path) as f:
        return json.load(f)


def test_report_flags_the_spare_only():
    doc = load(SPARE)
    lines, flags, verdict = g.report(doc)
    assert list(flags) == [22] and set(verdict.values()) == {"ok"}
    assert any(ln.startswith("FLAG [D3] TPC 4 (the spare core): hbm_read solo 1.66x") for ln in lines)
    args = types.SimpleNamespace(flag=None, no_reference=False)
    g.finish(doc, args)
    assert doc["status"] == "flagged" and "FLAG [D3] TPC 4" in g.summarize(doc) and "[D3] TPC 4  " in g.summarize(doc)


def test_report_healthy_card():
    doc = load(HEALTHY)
    lines, flags, verdict = g.report(doc)
    assert flags == {} and set(verdict.values()) == {"ok"} and "No core over 1.05x in any test." in lines


def test_reference_only_for_its_settings():
    doc = load(SPARE)
    assert g.reference_for(doc) is not None
    assert g.reference_for({**doc, "settings": {"scale": 2.0}}) is None
    assert g.reference_for({**doc, "clock_mhz": [1500, 1650]}) is None
    assert g.reference_for(doc, no_reference=True) is None
    lines, flags, _ = g.report(doc, no_reference=True)  # card median: positions vary, flag at 1.10
    assert list(flags) == [22] and any("this card's median core" in ln for ln in lines)


def test_show_exit_codes():
    assert g.main(["--show", SPARE]) == 1
    assert g.main(["--show", HEALTHY]) == 0
