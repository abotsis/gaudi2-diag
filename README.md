# gaudi2-tpc-diag

Check every TPC core of a Gaudi2 card. The tool reports two things:

- **Factory binning:** which core slot was disabled at the factory and is now served by the chip's spare core.
- **Per-core timing:** each core is timed alone and with all cores busy, on compute, its local memory, HBM and SRAM.

The tool is one Python file. It needs nothing beyond Python 3.8+ and the habanalabs kernel driver: no Synapse,
no hl-thunk, no compiler. The small TPC program it runs is embedded in the file, with its source.

## Why

A Gaudi2 die has 25 TPC cores: 24 slots plus one spare. When a core fails factory test, it is fused off and the
spare (physically DCORE0 TPC 6) serves its slot. The card still shows 24 cores. On the cards this was developed
on, every spare in use reached HBM more slowly than a regular core: 1.10x to 1.81x when working alone. Compute
and SRAM speed were normal.

Most kernels split work evenly over the 24 cores, so one slow core sets the time of every memory-heavy kernel.
On the worst card, stock Synapse ops ran 5-21% slower. The driver logs nothing about it, so the binning has to be
read and the cores measured.

## Install

Copy the single file and run it:

```
curl -O <url>/gaudi2_tpc_diag.py      # or copy it from this repository
sudo python3 gaudi2_tpc_diag.py all
```

Or install the `gaudi2-tpc-diag` command:

```
pipx install .                         # from a checkout, or: pip install .
sudo gaudi2-tpc-diag all
```

It needs read/write access to `/dev/accel/*`, which usually means root.

## Use

```
gaudi2_tpc_diag.py all                      # every Gaudi2 card, in parallel, then a summary table
gaudi2_tpc_diag.py all --binning            # binning only: instant, works while the cards are in use
gaudi2_tpc_diag.py /dev/accel/accel6        # one card, full report
gaudi2_tpc_diag.py 0000:4e:00.0             # a card by PCI address (accel numbers change across reboots)
gaudi2_tpc_diag.py all -v --out-dir results # every card's full report too, and keep the reports and JSON
gaudi2_tpc_diag.py --show results/accel6.json   # print a saved result again (for results sent to you)
```

A timing run takes about 2 seconds of tests per card, and all cards run in parallel. It needs the card to
itself. A card that another process has open shows as busy: its timing is skipped, and its binning is still
reported.

Exit status:

| code | meaning |
|---|---|
| 0 | all checked cards healthy |
| 1 | a core, or a whole test on a card, flagged |
| 2 | error |
| 3 | a card was busy |

## Output

The summary table for 8 cards: three use their spare, and all three spares are flagged.

```
accel  PCI           module  spare serves   result
    0  0000:33:00.0       2  [D0] TPC 1     FLAG [D0] TPC 1: hbm_read solo 1.10x, hbm_write solo 1.10x
    1  0000:9a:00.0       6  unused         ok
    ...
    5  0000:b3:00.0       4  [D2] TPC 0     FLAG [D2] TPC 0: hbm_read solo 1.25x, hbm_write solo 1.35x, hbm_write all 1.13x
    6  0000:4e:00.0       1  [D3] TPC 4     FLAG [D3] TPC 4: hbm_read solo 1.66x, hbm_read all 1.27x, hbm_write solo 1.81x, hbm_write all 1.50x
```

A one-card report lists every core's time in µs for each test, alone (solo) and with all cores running (all),
with a ratio:

```
slot core               vpu solo        vpu all  ...  hbm_read solo   hbm_read all hbm_write solo  hbm_write all ...
  21 [D3] TPC 3       2997 1.00x     3002 1.00x  ...     1921 1.00x     2860 0.99x     2015 1.00x     2941 0.98x ...
  22 [D3] TPC 4       3003 1.00x     3002 1.00x  ...     3362 1.66x     3687 1.28x     3883 1.81x     4462 1.49x ...  <- spare core
```

Below that come card-level lines: GB/s per core and for the whole card, the share of the 2.45 TB/s HBM spec, an
OK/OFF verdict against the reference, and the flags.

| test | what one iteration does | per run |
|---|---|---|
| vpu | 8 vector FMAs (64 f32 lanes) in registers, no memory | 450000 iterations |
| vlm | 2 loads, 2 FMAs, 2 stores in the core's local vector memory | 300000 |
| hbm_read | read the core's own 16 MiB slab of HBM | 17 passes |
| hbm_write | write that slab | 18 passes |
| sram_read | read the core's own 256 KiB slab of on-chip SRAM | 1260 passes |

### What the ratios are compared with

Healthy cores differ by up to ~5% on memory tests, depending on their position on the die. The file therefore
carries a per-slot reference: the median of 5 healthy HL-225 cards at 1650 MHz. On those cards every slot was
within 0.1% alone and 1.2% with all cores busy, and repeat runs agreed within 2%. Against the reference, a core
over 1.05x is flagged.

The reference applies only to an HL-225 at 1650 MHz run with default settings. Elsewhere (another Gaudi2
variant, another clock, `--scale`, `--compile`) each core is compared with the card's median core and flagged
over 1.10x. `--no-reference` forces that comparison.

A flagged core that is slow on hbm/sram but normal on vpu/vlm computes at full speed and has a slow path to
memory. A whole test that is off on a card (median core more than 3% from the reference) usually means a lower
clock, a power cap or throttling.

## How it works

Binning comes from the firmware's device record. The driver returns it for `HL_INFO_DEV_SIGNED` on the control
device `/dev/accel/accel_controlD<N>`, which needs no card lock. Field `tpc_binning_mask`:

- bit k (k < 24) means slot k is served by the spare;
- bit 24 alone means the spare is unused;
- a second binned slot would be served by `[D3] TPC 5`, and the card would lose a slot.

Timing uses plain ioctls on the compute device:

1. Map a host buffer and allocate HBM.
2. Fill the test buffers by DMA. Reading HBM that was never written raises ECC errors, so every byte is written first.
3. Copy the TPC program to HBM.
4. Give each core one command buffer on its own queue. It writes the TPC descriptor registers, prefetches the
   program into the instruction cache, and waits at a start gate (a sync-object monitor shared by all cores).
   Then it starts the core and waits for the core's completion signal.
5. One DMA-queue command opens the gate.

A core's time runs from the gate opening to its queue's completion, using the driver's completion timestamps
(`HL_CS_FLAGS_TIMESTAMP`). Completions handled in one interrupt share a timestamp, so the resolution is a few
µs, about 0.1-0.3% of a 3 ms run. Only cores the driver reports as enabled are used.

## Safety

The tool writes TPC registers through the cards' own command queues, as any Gaudi2 runtime does. If a launch
never finished, the driver would time the work out and reset that card. Run it on idle cards, not under
production load. In development it ran on 8 HL-225 cards several times each (thousands of launches) without a reset.

## Tested with

Driver 1.24.1, firmware 1.24.0, 8x HL-225 (Gaudi2) in one system, and Python 3.8, 3.12 and 3.13. The structure
layouts come from driver 1.24's headers. On another driver, the tool reports binning as unavailable if the
record doesn't look as expected. It refuses non-Gaudi2 devices.

## Development

```
template/gaudi2_tpc_diag.py.in   the script, with three placeholders
template/tpc_diag_kernel.c       the TPC program (TPC-C)
template/tpc_diag_kernel.o       its object (tpc-clang -x c -march=gaudi2 -O2)
template/reference.json          the per-slot reference
tools/bundle.py                  builds gaudi2_tpc_diag.py (--compile rebuilds the object, --check compares)
tests/                           offline tests: python3 -m pytest tests
```

A rebuilt TPC object changes the timings, so measure healthy cards again for `reference.json`:
`gaudi2_tpc_diag.py all --out-dir runs`, then `tools/make_reference.py runs/*.json`. It takes the cards whose
spare is unused, the per-slot median of each test, and writes `template/reference.json`. Then run `tools/bundle.py`.
