#!/usr/bin/env python3
"""gaudi2_tpc_diag: check every TPC core of a Gaudi2 card, from Python alone.

    gaudi2_tpc_diag.py /dev/accel/accel6        # one card (it must be idle): binning + per-core times
    gaudi2_tpc_diag.py all                      # every Gaudi2 card, in parallel, with a summary table
    gaudi2_tpc_diag.py all --binning            # binning only: no card lock, works while cards are busy
    gaudi2_tpc_diag.py 0000:4e:00.0 --json r.json   # a PCI address works too (stable across reboots)
    gaudi2_tpc_diag.py --show r.json            # print a saved result again

It needs only Python 3.8+ and the habanalabs driver: no Synapse, no hl-thunk, no compiler. It reports:

1. Binning: the firmware's tpc_binning_mask, i.e. which TPC slot the factory disabled. The chip's one spare
   core (physically DCORE0 TPC 6) then serves that slot. Read from the control device, so it needs no lock.
2. Per-core times: a small TPC program (embedded in this file, source included) runs on each core alone and
   on all cores at once: vector FMAs (vpu), the core's local memory (vlm), HBM read, HBM write, SRAM read.
   Each test does a fixed amount of work, about 3 ms on a healthy HL-225.
3. Flags: each core against the reference for its slot (healthy HL-225 cards at 1650 MHz; cores differ by up
   to ~5% by position on the die), else against the card's median core. Over 1.05x (reference) or 1.10x
   (card median) is flagged, with whether compute or only the path to memory is slow.

Exit status: 0 all checked cards healthy, 1 a core or test flagged, 2 an error, 3 a card was busy (its
timing skipped, binning still shown).

The timing run opens the card exclusively and launches work on it directly. Run it on idle cards only: if a
launch ever failed to finish, the driver would reset the card after its command-submission timeout.
"""

import argparse
import base64
import ctypes
import fcntl
import json
import mmap
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zlib

__version__ = "0.1.0"
TESTED = "driver 1.24.1, firmware 1.24.0, HL-225 (Gaudi2), Python 3.8-3.13"

# ----------------------------------------------------------------------------------------------------------
# The TPC program. KERNEL_ELF is tpc-clang's object for KERNEL_SOURCE (-x c -march=gaudi2 -O2);
# --compile rebuilds it from the source with the installed tpc-clang instead.
KERNEL_SOURCE = r"""// Gaudi2 per-TPC diagnostic kernel. One index-space member per TPC: member j = the TPC's slot.
// tensors: 0 buf (64, R) f32 (HBM or SRAM), 1 out (64, 24) f32 (one result row per slot)
// mode 0 VPU : `iters` iterations of 8 independent FMA chains (a += k * b) in registers, no memory traffic
// mode 1 VLM : `iters` iterations of 2 loads, 2 FMAs, 2 stores in the TPC's local vector memory
// mode 2 READ: `iters` passes reading rows [j*slab, j*slab + rows) of buf (256 B a row)
// mode 3 WRITE: `iters` passes writing those rows
__local__ float64 VB[64];

void main(tensor buf, tensor out, int mode, int iters, int rows, int slab)
{
    const int5 off = get_index_space_offset();
    const int j = off[0];
    const float64 k = 0.999999f;
    const float64 b = 1e-7f;
    float64 r = 0.0f;
    if (mode == 0) {
        float64 a0 = 1.0f, a1 = 1.1f, a2 = 1.2f, a3 = 1.3f, a4 = 1.4f, a5 = 1.5f, a6 = 1.6f, a7 = 1.7f;
        for (int i = 0; i < iters; i++) {
            a0 = v_f32_mac_b(k, b, a0);
            a1 = v_f32_mac_b(k, b, a1);
            a2 = v_f32_mac_b(k, b, a2);
            a3 = v_f32_mac_b(k, b, a3);
            a4 = v_f32_mac_b(k, b, a4);
            a5 = v_f32_mac_b(k, b, a5);
            a6 = v_f32_mac_b(k, b, a6);
            a7 = v_f32_mac_b(k, b, a7);
        }
        r = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    } else if (mode == 1) {
        for (int q = 0; q < 64; q++)
            VB[q] = 1.0f;
        for (int i = 0; i < iters; i++) {
            const float64 v0 = VB[i & 63];
            const float64 v1 = VB[(i + 16) & 63];
            VB[(i + 32) & 63] = v_f32_mac_b(v0, k, b);
            VB[(i + 48) & 63] = v_f32_mac_b(v1, k, b);
        }
        for (int q = 0; q < 64; q++)
            r += VB[q];
    } else if (mode == 2) {
        const int row0 = j * slab;
        float64 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int p = 0; p < iters; p++) {
            for (int row = row0; row < row0 + rows; row += 4) {
                s0 += v_f32_ld_tnsr_b((int5){0, row, 0, 0, 0}, buf);
                s1 += v_f32_ld_tnsr_b((int5){0, row + 1, 0, 0, 0}, buf);
                s2 += v_f32_ld_tnsr_b((int5){0, row + 2, 0, 0, 0}, buf);
                s3 += v_f32_ld_tnsr_b((int5){0, row + 3, 0, 0, 0}, buf);
            }
        }
        r = (s0 + s1) + (s2 + s3);
    } else {
        const int row0 = j * slab;
        const float64 v = 0.5f;
        for (int p = 0; p < iters; p++) {
            for (int row = row0; row < row0 + rows; row += 4) {
                v_f32_st_tnsr((int5){0, row, 0, 0, 0}, buf, v);
                v_f32_st_tnsr((int5){0, row + 1, 0, 0, 0}, buf, v);
                v_f32_st_tnsr((int5){0, row + 2, 0, 0, 0}, buf, v);
                v_f32_st_tnsr((int5){0, row + 3, 0, 0, 0}, buf, v);
            }
        }
        r = v;
    }
    v_f32_st_tnsr((int5){0, j, 0, 0, 0}, out, r);
}
"""
KERNEL_ELF_B64 = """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
vhVz/lj0NekOD4t0tJTWE2bB6wsjuDtZLFhIr4aynQnSjOmE/5zRKplzDAFB3F4ogrQc/UZht+S/Q8XbOdhbIL2OJGcoDmMuhEKM
11IxNsZNtjUFU46/0vg8IyvSmyrNIwLeTqf2gM7YhLBerfcSOeXZuJaxtfZy79i6gCbG7miVY+Vmax5Bg2uqBq6+f6ByYau4uRkC
bQm+W2RZ5R3TMnU9uvpqjnbDhrUZ7yiMmBMDmxYLH90j3m6NgL6DumsfYb0aSu1XM4yg1mDf7qV4fd0GhjlSBRPbg5yBjy7Rbpa+
V+r/zZQIAYMQnZWg61yrvxpdLS/yx9Ad+70mZQRsgm0vuDLjcIuyqNky8xKXlly6KWutbMac8g18YnhGRDrxXCwX+8f69EJ2OOwq
rS9tIqbMPTjD0FsoyDnslBRLZBvwQlvWNiXreFwxDE9b1wzDZ14tP2URvCjDduWc5iaXoOvatKdooubm9B9CY/g3YdVn49astZEB
N0GNZXgODL/AmALDs85vgs0g14a3fl+pPChBm95rJQFH4qZcOTjjcN2Xr7LZtQzGJe6qONaWrLWu4p9guHNTDAz/e/kc2FbusPwt
F15dH0pHF8RdJWMNw0VfbEqXb5pvSyP+CVpn47DX0CahpSixz7elt96FDX8OalSQjQI7dE/pjsM3TqKC/vfxa8J2rvFeOuYWjEVB
n0/LbBnbSL/aLL7EPRFXCcbI5sxVgcu2pIEx0756GjaYn8CYO68G0zbB9u2eya9CT8RJRuR+vIk9nAqeK/A1RtY4Kt8+3jIn4O0Z
lOodE14L691GqVY986ux3aml1H71hwPTWs9LWnAM+7V4RHFvUHHKnc48LPj7EzdXs1iz7nwmTX1/5tQPXKIX89O6bDMKGAkrtH+m
TZvMKrLP+P79yC29QSE3MuekJHQXFDh33FgrbJ1TZ0ntnnPu/UVBghF8Ilj8eYb+Gj6FxE/h+yo4e+DDQK5TdMKsfXZTUmbPxZJP
24nhofj01V+njy5h9cw++W5reHEv84jl83dVFFem9nW83plTrX96o8+QT/7rTEtpKK1q5jihjFhfcu6WKq7o/FPMY65/1sfVD/+h
IOX6vi2B4ew9N2+v99T/+A2pulq7C/c7zqrWddL8Rezq92PqZmU2x2TSK04+syOcNPXmD348kuvs2jmZzUmZn7qCgvDUE5s+uzxg
Lr3vjQ1ChLe0E6Wyo4hsz18iSy3cYse84tZTRglf9D/vl9W7yWtu3wrPmRsu2Tu8YMpGov6phLBjJytUBRsm3967yO/zAAIstH3G
HjdBBj74bC+fGV4Ue/bdp5nhtBuu/fVk8f6ncU0pnCdF7OYv/MMlKaf2fU8Wf5yJsK7bVQKgsKbIlmv/ipyV9Zxg+vmCD1yp+TM/
u93mdulX+48JIGIbh7Hzy3NokgUvYicuxWJ7P49rVk5FvD+ynFopzfGyA7uSHof9MZgJ/Gd34wGYLoRxkV33uX+4U3Tq9ggeKCqK
5eolONv+xssGVPzlN4fd05z72Z1tRe65fNDOkeTn/qib5fANWijhNvN3BTD3MxuJY4fiivakBWzUFtvMC8zARX82Jh+4XkzNW3/u
BWv4k8fYc+NLiPXOr/2lBRvGzq9xOkte+H0gOOTm/ojgovdjJNLU2XURGieWam9jgoG9t1/xeCJ3TcA0jwsWKDGwUrsBZ4jY7072
5zhFrsIICdblWKBCHbqtqOOfWQK35Wn6Bpx+nDUyshUrZci6DV/sVY1oVn7//l/8BZJwnCteWKP7AA/kTMbWsn/96ZlVyAHFC1aj
QleGbH8qNf+NsgJyEp3ayDlxCYyjJS9O4hzvnf5Cyvw1CPfBGbL48lwHzPCtorqogBHaorynI6sstIJQC7+r+mSNoATrar+4uBlC
F7vecmYrWf96a6pk2XMJMC3wy/czz6HMhfQ0fH0ZZe7wT0vOvZvF9BiZuXoCwh1n7fn0HOabxspmmp+IvWp12FSSJkO3CdXvaltQ
kaN/mezVf4NPJZfvD7pvPVKWvtLuzLkV7SAX++bbFaMtbv+8stZthuXGrRII8tS5Ezz7wWf7vwj0rOGbunc9+0fap5FvWmaF0o4T
s2fePrmDnF/JuT1VgRC8mzcXudeqa596pu/2k/bKghOcrK1/YReXtqyWkKM3PXeGkjYseM4jvVnW4LbFcWZtjNvQnZcPUfac3Ps9
Zc/32g889lSvP/MHjz2LLldsKgri3HGKChYbSIcakgNm3SlIObFMd5CC/+VMOwW/0dBMLmXr5cIpsG5/Y/N18+wze9N+sHXlhHzO
DhKHhrafSFstcpNl6FrxOmfOATwwjjTmm91+lLQngJL2BlPSu1UDXFH9xss73LP97IMzlHRkAYMvlMiaaO5QrdR/6DF3z8yX3/KY
qz35O64I65IdprrWn3mb6rp8KMHjozP706h999Zzw2aRC8ieRKbwzAUnfTf+WWduWePIveD63jSPsd/dXOdpek8e/NSLdAzDkzGs
E8OwBf7prB3C/EjGsa0dwbbKT677S3erWuyS0+JTUkIbcZ1o3MteySla4D+JtVOYL2Ac3yoNB5gh0LpbVVIPsN15AJPxHXvZ7yDY
AgRLBJh1FE39yfUgYGM1EKfFjfkcbcRRBLsKsLXVCJYNsI4ogGHDgK2xAdh68oHtCoLdQrCVCPYkUhoDMCeCXUGwuwiWNwZsiw0t
WLB2I8DsUwGGjwWYIwxgsnXItgKAPTsG2EShYNtLCDYfZioXwhSOjkQzfQFsOzEZYN8ituWI7QNwSFcZwPBUgFlGA2zeemBrL0Rs
sQB7B7GdRrZpQen5dIC1R4JSF4LdKYSZHowFpVeAzf97YLOvRGxPAkwWA2zOFwHWOwXYbiHYj0hpH4I1Aux8AVI6BmAlzWDb7iLk
3jiApYSB0sgAULoBTWEKwJyxABNsAljLVOTeOLBNHQZK0wKAbTtiKwaHWJ4A245uAqXXpwLbPxDsVcQ2C9jsv0d+exr5bTyw1W4B
mHMawMrHgtLdAFv7K2DrehPF9BmAuSYAG/ZrgDVOB6XdY4HtMihda0aw/Qi2CMESAVaLYN3TgU0yDmD84QBrRrZ9DDC+CvlNDEpl
21AUZgCbBsEyEWw7gh2BKUg1KN/SgU3yMrDtmgkw1ziwrWo42PYewPK/RBmiRxmSAWycVwDWVAxKZzwBbLsQ2+cI9jVySDXADNkA
cyHYTQRb9YQD48N6yEPPnGyVcBs7sZC4j+v9phAYvdTVaRvL8d8hstCnKuQdoSynJPwP7VhAHU4Exo4YmWAVcepxXpEiMMgh4WI7
RNM8mJ3tLjpNTgTSs8JU8pc+su6M3zH+606x9uJ+hTUGQ6OqiHVvi9bfkDSnlm6plm/bW/XKbauU29jBdVgjtuOjd1pHv45H7rZG
HsB5B628HjzqhDXqLB7da42+hsdsxve4aDYrJ/BiUXi5fPRl6xj1jtfUHTFYZwmvkTZ5tkqukPhXtvov5XAKkZaiE1vUkSeXx3Dr
OribgV86ul0aua8j0inldXfwjkqjTnVEuaTRVzqir0tj4jwPzFUR6PlcDBOHcMbU4a97HwpWsTFsKpRh9M2ZNMyNaYO/JPib4Xlm
fZ4Hi0r0rB3X8xjeUQ/+M8/3DalH+Lg+Xzymvg1A83l+nUF9FyvO/TwOetCPKlE7KwHDokGOwfpLqh09RxWF9ZdU+688zw9TJdVu
AHk01l9S7c+DPArrL6l2zGceNMpOj7cWga8K3L6KRX1z87RytQ49V5WoUVeozGqtKtFklhvNiQaROpNsNxuUiYtV5kS1rlxVm2gy
yJWqRH1FhUll9nZr5crEmvTUihQxVaiTB3KqdOUDGTXliWadyTgIj3pMZt8ezzNiD/vIFxAkGfV6c1KloVpoUhrlZmUlenRMWK6W
L04yGZXkc2SoUrZUZdSpNIlKb5yTkogp8upytZgwqIzCOSX5BMLp9CazWkl40MRTOhVBekJIeoLQqrQKlRGNIGDERKq+hMglzJUq
1PaEiTBp9ObEQOA3q3QmvdE0kRARiuoKQpCemkDMiidgnoSgKG8moTcSs2dJZ8YnEMmEvtrsBohTPQg96DaqTNUaM2HULyN1IuZ4
xKzVl6uAdW7J08REQqY2q4wmGYEKuVmt15kIfQWRSRpugFCg/zMpnClF/2+ihj6BnJiQSywlxhOKeMCAjsVqE2JIIHR6NCO9cTlh
NsorKtRKr65kYu6MmffVJSY0enk5EIiRIrI0mfVgPOLvd4xGr5RriBqVEvo8irwKxMSsydKCfgUGuckE440qeblatxh5wEQsWDLe
pJErEgh3SUwgm+ORBaR/xWnpRB4hR639Xkohnpk1dc7ke5iXGdVmxGyu1JtUJFFgWRlpYVkZUQHzMaenEnPzFqSnLsoODKzRq8sJ
tHgE7qAihQmeAKPYJcBMzaRCt6R2OxSJiNotIaPjA1cGEvBSguvMqDUNzK+A/IFFV0amWhmZamXuRSeIzx4IJ3MN+haIFvn2UAYv
hV5RYhb5qhgKoABAskqY4emkmo3kOJGnVQ3OJJ2XC63xhNtiX7hchGgAn0DIk0kxGYliUhQjMYUUU5CYSoqpSEwjxTQkppNiOhIz
SJEyidQDXhWQfkR2ZUOR43YpiBMm+FqEXqQ1NWWwaspgbypTCJYmEJAlclF89kBc8tC45ME48dA48WBcytC4lMG41KFxqYNxaUPj
0gbj0ofGpQ/GZQyNy/DBrfZKKAUEAvDlBOQReBeAHyag2ZAVAcxiArKF7ElHcka8h2g1odLAIvJNm+QBaUOFs8odzioIZ3oqlBDL
ARbDeqta5EmtX5oNA/O9BuUG0KqJcUR6yqLsn4Mmu6ECNUwuOT1+qBFUd4rY0z3IwzWiBAJ5OX7oYamZ9xmWfM+w1Y/uPSPa2EkX
3jcsYl9v9W8qsEchPy2BiwLapLLvWfAmkWeDSCBMyf2iuF9MGbCDDLDb4Lbb0B82w71h86LRxS6XtCiblHPc1rk3e3cTTDN18Hj0
AisnUI7VlJehgwU4F7Gmxa+EyMDYBELk/rc6Ae3hg+JEkiQ/kATlx0MQiR+GSPwQRCkPQ5Ty80Sr77fkkdNg0uS6RiaDuoHL+pES
ZtCSIpMi7T+aFG6/mcyk3342GRKImiG8/zPjh8iDX8Ih/j/AkfJAjvslQI0n2IE/p2SJLz153jEC/erA/vum6ZNnFU+eMbW48Km8
yVOmFhPTySN0sVyrmrhg0Cl8ERHbj55cTH5HHRsjVCqTxxBjhGaj2qBRgQSjUF2lVZuFesUSJAu1RpVGXiuEdzipkedP1FyuNskV
GpWwwqhCA4VKjUpuFMpNZqFCBSmkEirkyqVwEvbFojsQYY3KqK5Qq4yoA53uhBVq6NKB0W79A+8dSFS/aiHaVDXQCLdQcNNA9g74
/kuuXIO6hRVaublSqDIadXqyWmEQwjKBI7bSnKvXkU06vdCor9ahs64QoUkyci0Zq9FxWSjXqOVwbEXtz5CrC1F4vlpDNmrVJhMa
rQBaD65ap9bBIReGrlCRc38GbNAbc9GzU2oleLWiWqckZ1KuUmrk7gM9aQ66rSkXKtRmJUwx11OSPUh1JpIUpJicjmSTRguFW9Yi
x5KNpJqK5cqKxSDrloLBWq1el1shh01lAFKlc0cE7iGEBqPKBwGh9txEefnR7Z3JoFLCtNwkiFpRrdbAaV7Yb2lStcmYpFErksgv
ISW5byzJhsXkXV+iQjnABo1ebxBW60zLgKFSaK6Em5dKvaY8VzQAVQ5hk+rkmuUmtSnXna1yI5zchUpDNdTc1KhZjSKHZgzzMZkG
cJjhnsYMd6tyjTtn1bXgajIwkLHCZXIjRG0xqUylqF68GG5OzSiQi3MXlyvIECj1EHf5YhVJr9a4c7Fcbcy9/70wGgeG6KuNShWC
3s9BCPcUOQGTuTzXqMzKIjWSljyiugr3lDRqWL4oeG6mxbpqpdCTtrmpieJE0okV8vJyaCLHoSXyiDf15KqqhTflo49VjqF+K8Pz
kwfooxNGCPpA6Oz1pp3YvS8c+//59X/7O3uP9T3W91ifz3dYB79sPjID+67vK/TbT3Tv99OxW+gb6LT+epf3tx3d9RPoBzJ98E/B
/iXx76+/jcb74HNx6rel3PUIHP0ESn99Aqoz++tMnPotNXf9E/STOOz++k+oCOyvn0W/KxLUX/8G4X3696N+n/HotzFlw/rrhVBv
De6vj4G6K6S/norqPv2LPNIVofs3Rk2eemEQqjPI/zdAr2xya/cjv/tLfgeager+2ERPXcbBsDDg+62n7g96QjEmNnIUF0s0q2rN
GEoCrUoHAjqTwHVbbyBPqBj6oLvMffVUGbFE98l4qq5Cj6EzJ5ao05tViVOKn4aLLpxTYTgkTZnnkoiRn5ST57FyVXkiHDmrNSos
0X0pd0MVSuzej7kT4fxhliugXK4lSwTRqszycrlZjiXOyMsTlWV5ymRKyKQaKCGDaqCEdKqBEtKoBq+Q6hHEKVQLJYjFVAsliJOp
FkoQi6gW0cNftDZ7/l+Hen0yB8Pm4fdesnHPH5XeqZ649q8v92vFoMv8Zo47fwbjjIN+I8nypDuvvL8V4SkTB+GOTnXn22AcMQjH
mebOw8G4nR6c93cNi935OBiHSnxGn576aZ2tTw19lGF6ZMrlCGelD8Thnt/M9PXLqNlD8yE1dB+93XPctrIH4bYP+n0oLvC14+7+
CI+f0Rz+N9P0Tmg="""

# ----------------------------------------------------------------------------------------------------------
# Driver interface (include/uapi/drm/habanalabs_accel.h, driver 1.24)


def _iowr(nr, size):
    return (3 << 30) | (size << 16) | (ord("d") << 8) | (0x40 + nr)


IOCTL_INFO = _iowr(0x00, 24)  # struct hl_info_args
IOCTL_CS = _iowr(0x02, 48)  # union hl_cs_args
IOCTL_WAIT_CS = _iowr(0x03, 56)  # union hl_wait_cs_args
IOCTL_MEMORY = _iowr(0x04, 40)  # union hl_mem_args

INFO_HW_IP_INFO, INFO_CLK_RATE, INFO_SYNC_MANAGER, INFO_DEV_SIGNED = 0, 8, 14, 40
MEM_OP_ALLOC, MEM_OP_FREE, MEM_OP_MAP, MEM_OP_UNMAP = 0, 1, 2, 3
MEM_USERPTR = 0x4
CS_CHUNK_USER_ALLOC_CB = 0x1
CS_FLAGS_TIMESTAMP = 0x20
WAIT_STATUS = {0: "completed", 1: "busy", 2: "timed out", 3: "aborted"}
WAIT_FLAG_TIMESTAMP_VLD = 0x2

# struct cpucp_info (include/linux/habanalabs/cpucp_if.h) inside hl_info_signed.dev_info
SIGNED_SIZE, SIGNED_DEV_INFO = 7944, 2822
CPUCP_FUSE_VERSION, CPUCP_CPUCP_VERSION, CPUCP_CARD_NAME, CPUCP_TPC_BINNING = 1172, 1428, 1568, 1584

# ----------------------------------------------------------------------------------------------------------
# Gaudi2 addresses (asic_reg headers; the TPC descriptor layout as Synapse 1.24's graph compiler writes it)
CFG_BASE = 0x1000_007F_F800_0000
TPC_COUNT = 24
SPARE_TPC = 24  # DCORE0 TPC 6
TPC_QUEUE_BASE = (20, 60, 96, 132)  # GAUDI2_QUEUE_ID_DCORE{d}_TPC_0_0; stream 0 of TPC t is base + 4t
PDMA0_QUEUE = 0  # GAUDI2_QUEUE_ID_PDMA_0_0

# Register offsets inside a TPC engine's block, as WREG_32 addresses them (QMAN block = engine block + 0xa000)
TPC_DESC_REG = 0xB5DC  # Gaudi2TpcDesc: 16 tensor descriptors x 20 words, then sync object + non-tensor part
TPC_DESC_WORDS = 375
TPC_TENSOR_WORDS = 20
TPC_SO_WORD = (0xBADC - TPC_DESC_REG) // 4  # sync object: message, then 32-bit address
TPC_KERNEL_BASE_WORD = (0xBAE4 - TPC_DESC_REG) // 4
TPC_TID_WORD = (0xBAEC - TPC_DESC_REG) // 4  # tid_base_dim_d, tid_size_dim_d pairs
TPC_KERNEL_CONFIG_WORD = (0xBB14 - TPC_DESC_REG) // 4
TPC_SRF_WORD = (0xBB20 - TPC_DESC_REG) // 4
TPC_CMD_REG = 0xBD94
TPC_EXECUTE_REG = 0xBD98
TPC_ICACHE_BASE_LO_REG, TPC_ICACHE_BASE_HI_REG = 0xBDA0, 0xBDA4
TPC_CMD_ICACHE_INVALIDATE_PREFETCH = 0x11  # invalidate + prefetch 64 KB from the icache base
KERNEL_CONFIG_BASE = 1 << 1 | 32 << 8 | 6 << 16  # aso_evict_l0, read token 32, write token 6
KERNEL_CONFIG_IRF32 = 1 << 24
DTYPE_F32 = 7
SO_INC1 = 0x8000_0001  # sync-object update: add 1


def tpc_qm_base(i):
    """Full address of TPC i's QMAN block (i = 6 * dcore + tpc)."""
    return CFG_BASE + 0x400A000 + (i // 6) * 0x200000 + (i % 6) * 0x10000


def tpc_fence2_addr(i):
    """TPC i's QMAN CP_FENCE2_RDATA_0: a write releases a FENCE id 2 in stream 0."""
    return tpc_qm_base(i) + 0x2B8


SM0 = CFG_BASE + 0x4100000  # DCORE0 sync manager objects


def sob_addr(s):
    return SM0 + 4 * s


def mon_reg(off, m):
    return SM0 + off + 4 * m


MON_PAY_ADDRL, MON_PAY_ADDRH, MON_PAY_DATA, MON_ARM, MON_CONFIG = 0x8000, 0xA000, 0xC000, 0xE000, 0x10000


def tpc_name(i):
    return f"[D{i // 6}] TPC {i % 6}" if i < TPC_COUNT else "[D0] TPC 6 (spare)"


# ----------------------------------------------------------------------------------------------------------
# QMAN packets (gaudi2_packets.h)
OP_WREG_32, OP_WREG_BULK, OP_MSG_LONG, OP_FENCE, OP_LIN_DMA, OP_NOP = 0x1, 0x2, 0x3, 0x8, 0x9, 0xA


def _ctl(op, eb=False, mb=True):
    return (op & 0x1F) << 24 | int(eb) << 29 | int(mb) << 31


class Program:
    def __init__(self):
        self.b = bytearray()

    def _pair(self, a, c):
        self.b += struct.pack("<II", a & 0xFFFFFFFF, c & 0xFFFFFFFF)

    def wreg32(self, reg, val, eb=False):
        self._pair(val, (reg & 0xFFFF) << 8 | _ctl(OP_WREG_32, eb))

    def regs(self, reg, words, eb=False):
        """Consecutive registers: WREG_32 for an unaligned head, WREG_BULK for pairs, WREG_32 for a tail."""
        i, n = 0, len(words)
        if reg & 7 == 4:
            self.wreg32(reg, words[0], eb)
            i, eb = 1, False
        pairs = (n - i) // 2
        if pairs:
            at = reg + 4 * i
            self._pair(pairs, (at & 0xFFFF) << 8 | _ctl(OP_WREG_BULK, eb))
            self.b += struct.pack(f"<{2 * pairs}I", *words[i : i + 2 * pairs])
            i += 2 * pairs
            eb = False
        while i < n:
            self.wreg32(reg + 4 * i, words[i], eb)
            i, eb = i + 1, False

    def msg_long(self, addr, val):
        self._pair(val, _ctl(OP_MSG_LONG))
        self.b += struct.pack("<Q", addr)

    def fence2(self):
        """Wait until CP fence 2 >= 1, then decrement it by 1."""
        self._pair(1 | 1 << 16 | 2 << 30, _ctl(OP_FENCE))

    def lin_dma(self, src, dst, nbytes, memset=False):
        self._pair(nbytes, _ctl(OP_LIN_DMA) | int(memset) << 4)
        self.b += struct.pack("<QQ", src, dst)

    def nop(self):
        self._pair(0, _ctl(OP_NOP))

    def arm_wait(self, mon, sob, target, fence_addr):
        """Monitor `mon` writes 1 to `fence_addr` once SOB `sob` >= target; then wait on fence 2 for it."""
        self.msg_long(mon_reg(MON_CONFIG, mon), (sob >> 11 & 0xF) << 16)  # sync-object id bits above the group field
        self.msg_long(mon_reg(MON_PAY_ADDRL, mon), fence_addr & 0xFFFFFFFF)
        self.msg_long(mon_reg(MON_PAY_ADDRH, mon), fence_addr >> 32)
        self.msg_long(mon_reg(MON_PAY_DATA, mon), 1)
        mask = ~(1 << (sob & 7)) & 0xFF  # 0 bits are the watched objects of the group
        self.msg_long(mon_reg(MON_ARM, mon), (sob // 8) & 0xFF | mask << 8 | 0 << 16 | (target & 0x7FFF) << 17)
        self.fence2()


# ----------------------------------------------------------------------------------------------------------
# The kernel object


def elf_sections(elf):
    if elf[:4] != b"\x7fELF" or elf[4] != 1 or elf[5] != 1:
        raise ValueError("not a 32-bit little-endian ELF object")
    shoff = struct.unpack_from("<I", elf, 0x20)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x2E)
    hdr = [struct.unpack_from("<IIIIII", elf, shoff + k * shentsize) for k in range(shnum)]
    stroff = hdr[shstrndx][4]
    out = {}
    for name, _, _, _, off, size in hdr:
        nm = elf[stroff + name : elf.index(b"\0", stroff + name)].decode()
        out[nm] = elf[off : off + size]
    return out


def load_kernel(args):
    if args.kernel_elf:
        with open(args.kernel_elf, "rb") as f:
            elf = f.read()
        origin, kind = args.kernel_elf, "elf"
    elif args.compile:
        with tempfile.TemporaryDirectory() as d:
            src, obj = os.path.join(d, "k.c"), os.path.join(d, "k.o")
            with open(src, "w") as f:
                f.write(KERNEL_SOURCE)
            subprocess.run(["tpc-clang", "-x", "c", "-march=gaudi2", "-O2", "-c", src, "-o", obj], check=True)
            with open(obj, "rb") as f:
                elf = f.read()
        origin, kind = "compiled now from the embedded source", "compiled"
    else:
        elf = zlib.decompress(base64.b64decode(KERNEL_ELF_B64))
        origin, kind = "embedded object", "embedded"
    s = elf_sections(elf)
    text = s.get(".text")
    if not text:
        raise ValueError("kernel object has no .text")
    md = s.get(".tpc_metadata", b"")
    special = bool(md[4]) if len(md) > 46 else False
    unset_small_vlm = bool(md[46]) if len(md) > 46 else False
    irf32 = bool(md[41]) if len(md) > 41 else True
    return {"text": text, "small_vlm": special and not unset_small_vlm, "irf32": irf32, "origin": origin, "kind": kind}


# ----------------------------------------------------------------------------------------------------------
# Device


class DriverError(RuntimeError):
    pass


def _ioctl(fd, req, buf, what):
    while True:
        try:
            return fcntl.ioctl(fd, req, buf)
        except InterruptedError:
            continue
        except OSError as e:
            raise DriverError(f"{what}: {os.strerror(e.errno or 0)} (errno {e.errno})") from None


def info(fd, op, size, arg=0):
    out = ctypes.create_string_buffer(size)
    args = bytearray(struct.pack("<QIIII", ctypes.addressof(out), size, op, arg, 0))
    _ioctl(fd, IOCTL_INFO, args, f"INFO op {op}")
    return out.raw


def read_binning(fd):
    """The firmware's binning record (struct cpucp_info inside HL_INFO_DEV_SIGNED, driver 1.24 layout)."""
    raw = info(fd, INFO_DEV_SIGNED, SIGNED_SIZE, 0x5A17)
    n = struct.unpack_from("<H", raw, SIGNED_DEV_INFO - 2)[0]
    if not CPUCP_TPC_BINNING + 8 <= n <= SIGNED_SIZE - SIGNED_DEV_INFO:
        raise DriverError(f"firmware device record of {n} bytes: not the layout this tool knows ({TESTED})")
    d = raw[SIGNED_DEV_INFO : SIGNED_DEV_INFO + n]

    def cstr(o, size):
        return d[o : o + size].split(b"\0")[0].decode(errors="replace")

    rec = {
        "tpc_binning_mask": struct.unpack_from("<Q", d, CPUCP_TPC_BINNING)[0],
        "card_name": cstr(CPUCP_CARD_NAME, 16),
        "fuse_version": cstr(CPUCP_FUSE_VERSION, 128),
        "cpucp_version": cstr(CPUCP_CPUCP_VERSION, 128),
    }
    if not rec["card_name"].isprintable() or rec["tpc_binning_mask"] >> 25:
        raise DriverError(f"firmware device record does not look like the layout this tool knows ({TESTED})")
    return rec


def describe_binning(mask):
    """What the binning mask means, in the driver's terms (gaudi2_set_tpc_binning_masks)."""
    bits = [b for b in range(64) if mask >> b & 1]
    if not bits:
        return [], "no TPC binned (the spare is not reported as disabled)"
    if bits == [SPARE_TPC]:
        return [], "no core replaced: the spare core (DCORE0 TPC 6) is the disabled one, unused"
    subst = ["the spare core (DCORE0 TPC 6)", "[D3] TPC 5 (the card loses that slot)"]
    out = []
    for b in bits:
        if b != SPARE_TPC:
            out.append(b)
    lines = [f"{tpc_name(b)} (TPC {b}) disabled at the factory, served by {subst[min(k, 1)]}" for k, b in enumerate(out)]
    return out, "; ".join(lines)


class BusyError(DriverError):
    pass


def sysfs(index, name):
    try:
        with open(f"/sys/class/accel/accel{index}/device/{name}") as f:
            return f.read().strip()
    except OSError:
        return None


def check_gaudi2(index):
    """The device type of accel<index>, if it is a Gaudi2 (any variant); else an error."""
    t = sysfs(index, "device_type")
    if t is None:
        raise DriverError(f"accel{index}: no habanalabs device by that index")
    if not t.upper().startswith("GAUDI2"):
        raise DriverError(f"accel{index} is a {t}: this tool knows only Gaudi2 registers")
    return t


class Card:
    def __init__(self, index):
        self.index = index
        self.path = f"/dev/accel/accel{index}"
        self.device_type = check_gaudi2(index)
        self.driver = sysfs(index, "driver_ver") or "?"
        self.pci = os.path.basename(os.path.realpath(f"/sys/class/accel/accel{index}/device"))
        try:
            self.fd = os.open(self.path, os.O_RDWR | os.O_CLOEXEC)
        except OSError as e:
            if e.errno == 16:  # EBUSY: the driver allows one process per card
                raise BusyError(f"{self.path} is in use by another process") from None
            hint = " (run as root, or get read/write access to /dev/accel)" if e.errno == 13 else ""
            raise DriverError(f"open {self.path}: {os.strerror(e.errno or 0)}{hint}") from None
        self.maps = []  # (device VA, handle or None)
        try:
            hw = info(self.fd, INFO_HW_IP_INFO, 304)
            self.sram_base, self.dram_base, self.dram_size = struct.unpack_from("<QQQ", hw, 0)
            self.sram_size = struct.unpack_from("<I", hw, 24)[0]
            self.module_id = struct.unpack_from("<I", hw, 36)[0]
            self.tpc_mask = struct.unpack_from("<Q", hw, 216)[0] & ((1 << TPC_COUNT) - 1)
            self.card_name = hw[200:216].split(b"\0")[0].decode(errors="replace")
            if not self.tpc_mask:
                raise DriverError(f"the driver reports no enabled TPC (driver {self.driver}; tested: {TESTED})")
            self.clk_cur, self.clk_max = struct.unpack("<II", info(self.fd, INFO_CLK_RATE, 8))
            self.first_sob, self.first_mon = struct.unpack_from("<II", info(self.fd, INFO_SYNC_MANAGER, 16, 0), 0)
        except Exception:
            os.close(self.fd)
            raise

    def describe(self):
        return {
            "accel": self.index, "path": self.path, "pci": self.pci, "module": self.module_id, "card": self.card_name,
            "device_type": self.device_type, "driver": self.driver, "clock_mhz": [self.clk_cur, self.clk_max],
            "tpc_mask": self.tpc_mask,
        }

    def close(self):
        for va, handle in reversed(self.maps):
            try:
                self._mem(MEM_OP_UNMAP, struct.pack("<Q", va))
                if handle is not None:
                    self._mem(MEM_OP_FREE, struct.pack("<Q", handle))
            except DriverError:
                pass
        os.close(self.fd)

    def _mem(self, op, body, flags=0):
        args = bytearray(body.ljust(24, b"\0") + struct.pack("<IIII", op, flags, 0, 0))
        _ioctl(self.fd, IOCTL_MEMORY, args, f"MEMORY op {op}")
        return struct.unpack_from("<Q", args, 0)[0]

    def map_host(self, nbytes):
        """Anonymous host memory mapped into the card's address space: (mmap, host address, device VA)."""
        mm = mmap.mmap(-1, nbytes)
        host = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        va = self._mem(MEM_OP_MAP, struct.pack("<QQQ", host, 0, nbytes), MEM_USERPTR)
        self.maps.append((va, None))
        return mm, va

    def alloc_hbm(self, nbytes):
        handle = self._mem(MEM_OP_ALLOC, struct.pack("<QQ", nbytes, 0))
        va = self._mem(MEM_OP_MAP, struct.pack("<QQ", 0, handle))
        self.maps.append((va, handle))
        return va

    def submit(self, cb_va, cb_size, queue):
        chunk = ctypes.create_string_buffer(struct.pack("<QIIII", cb_va, queue, cb_size, CS_CHUNK_USER_ALLOC_CB, 0).ljust(64, b"\0"))
        args = bytearray(struct.pack("<QQQIIIII", 0, ctypes.addressof(chunk), 0, 0, 1, 0, CS_FLAGS_TIMESTAMP, 0).ljust(48, b"\0"))
        _ioctl(self.fd, IOCTL_CS, args, f"CS on queue {queue}")
        seq, status = struct.unpack_from("<QI", args, 0)
        if status != 0:
            raise DriverError(f"CS on queue {queue}: status {status}")
        return seq

    def wait(self, seq, timeout_s=20.0):
        """Block until CS `seq` completes; its completion time (CLOCK_MONOTONIC ns, the driver's interrupt time)."""
        args = bytearray(struct.pack("<QQII", seq, int(timeout_s * 1e6), 0, 0).ljust(56, b"\0"))
        _ioctl(self.fd, IOCTL_WAIT_CS, args, f"WAIT_CS {seq}")
        status, flags, ts = struct.unpack_from("<IIq", args, 0)
        if status != 0:
            raise DriverError(f"CS {seq} {WAIT_STATUS.get(status, status)}")
        if not flags & WAIT_FLAG_TIMESTAMP_VLD:
            raise DriverError(f"CS {seq}: no completion timestamp")
        return ts


# ----------------------------------------------------------------------------------------------------------
# Runs

HOST_BYTES = 4 << 20
OUT_OFF, CODE_OFF, CB_OFF, CB_SLOT = 0x0, 0x10000, 0x20000, 0x1000
CODE_WINDOW = 0x10000  # the TPC prefetches 64 KB of code: all of it must be written memory


class Bench:
    def __init__(self, card, kernel, hbm_slab_rows, sram_slab_rows):
        self.card, self.kernel = card, kernel
        self.host, self.host_va = card.map_host(HOST_BYTES)
        # sync objects / monitors: past the driver's reserved ones, a group of 8 aligned
        s0 = (card.first_sob + 15) // 8 * 8
        self.gate_sob = s0
        self.done_sob = [s0 + 8 + i for i in range(TPC_COUNT)]
        m0 = card.first_mon + 8
        self.gate_mon = [m0 + i for i in range(TPC_COUNT)]
        self.done_mon = [m0 + TPC_COUNT + i for i in range(TPC_COUNT)]
        self.round = 0
        self.cores = [i for i in range(TPC_COUNT) if card.tpc_mask >> i & 1]  # a disabled slot's queue would hang
        # memory: code (64 KB window) and the HBM test buffer in HBM, the SRAM buffer in SRAM
        self.hbm_rows, self.sram_rows = hbm_slab_rows, sram_slab_rows
        self.code_va = card.alloc_hbm(CODE_WINDOW)
        self.hbm_va = card.alloc_hbm(TPC_COUNT * hbm_slab_rows * 256)
        sram_need = TPC_COUNT * sram_slab_rows * 256
        self.sram_va = card.sram_base + (1 << 20)  # clear of the low end; the high end is kept clear too
        if sram_need + (2 << 20) > card.sram_size:
            raise DriverError(f"SRAM test needs {sram_need >> 20} MiB, the card offers {card.sram_size >> 20} MiB")
        self.out_va = self.host_va + OUT_OFF
        # upload the code, padded, and write every byte the tests will read (unwritten memory reads raise ECC errors)
        text = kernel["text"]
        self.host[CODE_OFF : CODE_OFF + CODE_WINDOW] = text + b"\0" * (CODE_WINDOW - len(text))
        p = Program()
        p.lin_dma(self.host_va + CODE_OFF, self.code_va, CODE_WINDOW)
        for base, nbytes in ((self.hbm_va, TPC_COUNT * hbm_slab_rows * 256), (self.sram_va, sram_need)):
            off = 0
            while off < nbytes:
                n = min(nbytes - off, 1 << 30)
                p.lin_dma(0, base + off, n, memset=True)
                off += n
        self.run_cb([(PDMA0_QUEUE, p)])

    def cb(self, slot, prog):
        off = CB_OFF + slot * CB_SLOT
        if len(prog.b) > CB_SLOT:
            raise RuntimeError("command buffer too large")
        self.host[off : off + len(prog.b)] = bytes(prog.b)
        return self.host_va + off, len(prog.b)

    def run_cb(self, progs):
        """Submit (queue, Program) pairs, wait for all; completion timestamps in submission order."""
        seqs = []
        for k, (q, p) in enumerate(progs):
            va, n = self.cb(TPC_COUNT + 2 + k, p)
            seqs.append(self.card.submit(va, n, q))
        return [self.card.wait(s) for s in seqs]

    def descriptor(self, i, mode, iters, rows, slab, buf_va, buf_rows):
        d = [0] * TPC_DESC_WORDS

        def tensor(t, base, sizes):
            w = [0] * TPC_TENSOR_WORDS
            last = max([k for k, s in enumerate(sizes) if s > 1] or [0])
            w[0], w[1], w[2] = base & 0xFFFFFFFF, base >> 32, 0
            w[3] = DTYPE_F32 | 0x1F << 8 | max(1, min(last, len(sizes) - 1)) << 16
            stride = 1
            for k in range(5):
                w[4 + 2 * k] = sizes[k] if k < len(sizes) else 1
                w[5 + 2 * k] = stride if k < len(sizes) else 0
                if k < len(sizes):
                    stride *= sizes[k]
                w[15 + k] = 0x10000
            d[t * TPC_TENSOR_WORDS : (t + 1) * TPC_TENSOR_WORDS] = w

        tensor(0, buf_va, [64, buf_rows])
        tensor(1, self.out_va, [64, TPC_COUNT])
        d[TPC_SO_WORD], d[TPC_SO_WORD + 1] = SO_INC1, sob_addr(self.done_sob[i]) & 0xFFFFFFFF
        d[TPC_KERNEL_BASE_WORD], d[TPC_KERNEL_BASE_WORD + 1] = self.code_va & 0xFFFFFFFF, self.code_va >> 32
        for dim in range(5):
            d[TPC_TID_WORD + 2 * dim] = i if dim == 0 else 0
            d[TPC_TID_WORD + 2 * dim + 1] = 1
        srf = [mode, iters, rows, slab]
        d[TPC_KERNEL_CONFIG_WORD] = KERNEL_CONFIG_BASE | int(self.kernel["small_vlm"]) | len(srf) << 2 | (KERNEL_CONFIG_IRF32 if self.kernel["irf32"] else 0)
        d[TPC_SRF_WORD : TPC_SRF_WORD + len(srf)] = srf
        return d

    def launch(self, tpcs, mode, iters, rows=0, slab=0, where="hbm"):
        """Run the kernel on `tpcs` at once; per-TPC microseconds from the common start."""
        buf_va, buf_rows = (self.hbm_va, TPC_COUNT * self.hbm_rows) if where == "hbm" else (self.sram_va, TPC_COUNT * self.sram_rows)
        self.round += 1
        # reset the gate
        g = Program()
        g.msg_long(sob_addr(self.gate_sob), 0)
        for i in tpcs:
            g.msg_long(sob_addr(self.done_sob[i]), 0)
        self.run_cb([(PDMA0_QUEUE, g)])
        seqs = []
        for i in tpcs:
            p = Program()
            # engine barriers: nothing changes under a kernel still running on this core
            p.wreg32(TPC_ICACHE_BASE_LO_REG, self.code_va & 0xFFFFFFFF, eb=True)
            p.wreg32(TPC_ICACHE_BASE_HI_REG, self.code_va >> 32)
            p.wreg32(TPC_CMD_REG, TPC_CMD_ICACHE_INVALIDATE_PREFETCH, eb=True)
            p.regs(TPC_DESC_REG, self.descriptor(i, mode, iters, rows, slab, buf_va, buf_rows), eb=True)
            p.arm_wait(self.gate_mon[i], self.gate_sob, 1, tpc_fence2_addr(i))  # start together
            p.wreg32(TPC_EXECUTE_REG, 1)
            p.arm_wait(self.done_mon[i], self.done_sob[i], 1, tpc_fence2_addr(i))  # the kernel's end
            p.nop()
            va, n = self.cb(i, p)
            seqs.append((i, self.card.submit(va, n, TPC_QUEUE_BASE[i // 6] + 4 * (i % 6))))
        go = Program()
        go.msg_long(sob_addr(self.gate_sob), SO_INC1)
        va, n = self.cb(TPC_COUNT, go)
        t0 = self.card.wait(self.card.submit(va, n, PDMA0_QUEUE))
        return {i: (self.card.wait(s) - t0) / 1000.0 for i, s in seqs}


TESTS = {
    # name: (mode, buffer, iterations, what one iteration does); about 3 ms a run on a healthy HL-225
    "vpu": (0, "hbm", 450000, "8 vector FMAs in registers"),
    "vlm": (1, "hbm", 300000, "2 loads, 2 FMAs, 2 stores in the core's local memory"),
    "hbm_read": (2, "hbm", 17, "a pass reading the core's 16 MiB slab of HBM"),
    "hbm_write": (3, "hbm", 18, "a pass writing the core's 16 MiB slab of HBM"),
    "sram_read": (2, "sram", 1260, "a pass reading the core's 256 KiB slab of SRAM"),
}
HBM_SPEC_GBS = 2450  # Gaudi2 HBM2E peak

# Reference: per-slot median times (us) of the five cards whose spare is unused, on one HL-225 host
# (2026-12-13, 1650 MHz, default settings). Healthy cores differ by slot (up to ~5% on memory tests).
REFERENCE = {"card":"HL225","clock_mhz":1650,"source":"median of 5 HL-225 cards with the spare unused, 2026-12-13","tests":{"vpu":{"solo":[3000.9,3001.0,3000.9,3000.9,3000.9,3001.1,3001.6,3001.6,3001.6,3001.9,3001.4,3001.4,3001.2,3001.6,3001.6,3001.6,3001.7,3001.9,3002.5,3001.8,3001.9,3001.9,3001.7,3001.8],"all":[3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5,3000.5]},"vlm":{"solo":[3001.8,3001.6,3001.5,3001.5,3001.7,3001.4,3002.1,3002.3,3002.3,3002.3,3002.0,3002.1,3002.0,3001.8,3002.0,3002.0,3002.1,3002.2,3002.5,3002.5,3002.5,3002.6,3002.6,3002.6],"all":[3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1,3001.1]},"hbm_read":{"solo":[2015.6,2025.6,1909.3,1917.8,1878.0,1867.9,2021.2,2026.6,1916.9,1924.0,1879.5,1874.0,1883.1,1874.5,1912.5,1936.3,2016.9,2011.7,1872.9,1874.7,1927.7,1921.1,2022.4,2023.7],"all":[2897.6,2897.6,2891.9,2895.1,2887.4,2888.2,2883.2,2883.2,2889.7,2889.7,2883.2,2889.7,2883.2,2889.7,2895.1,2895.1,2897.6,2897.6,2889.7,2882.1,2890.3,2883.2,2890.3,2891.9]},"hbm_write":{"solo":[2138.1,2124.0,2010.5,2029.3,1908.1,1918.0,2132.9,2124.3,2015.7,2024.8,1908.0,1920.3,1917.6,1929.2,2012.9,2013.4,2132.9,2123.5,1916.3,1936.6,2016.2,2013.9,2139.9,2127.3],"all":[2988.9,2988.9,2983.0,2984.3,2980.7,2980.7,2988.9,2988.9,2986.4,2988.9,2982.3,2984.3,2980.7,2980.7,2984.3,2984.3,2988.9,2988.9,2986.2,2983.6,2988.9,2988.9,2988.9,2988.9]},"sram_read":{"solo":[2155.6,2155.9,2155.9,2155.9,2155.6,2155.8,2156.4,2156.3,2156.2,2156.2,2156.1,2156.2,2156.0,2156.1,2156.2,2156.2,2156.5,2156.6,2156.9,2156.9,2156.7,2156.6,2156.7,2156.7],"all":[2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9,2949.9]}}}


def run_tests(bench, tests, repeats, scale, log):
    """Every test on each core alone, then on all cores at once: {test: result} with per-core medians in us."""
    cores = bench.cores
    results = {}
    for name in tests:
        mode, where, iters, what = TESTS[name]
        iters = max(1, round(iters * scale))
        rows = bench.hbm_rows if where == "hbm" else bench.sram_rows
        solo = {}
        for i in cores:
            solo[i] = statistics.median([bench.launch([i], mode, iters, rows, rows, where)[i] for _ in range(repeats)])
        runs = [bench.launch(cores, mode, iters, rows, rows, where) for _ in range(repeats)]
        together = {i: statistics.median([r[i] for r in runs]) for i in cores}
        nbytes = rows * 256 * iters if mode >= 2 else 0
        results[name] = {"what": what, "mode": mode, "buffer": where, "iterations": iters, "bytes_per_core": nbytes, "solo_us": solo, "all_us": together}
        log(f"{name:9}: {iters} x {what}: median core {statistics.median(solo.values()):.0f} us alone, {statistics.median(together.values()):.0f} us with all")
    return results


DEFAULT_SETTINGS = {"repeats": 3, "scale": 1.0, "hbm_mib": 16, "sram_kib": 256, "kernel": "embedded"}


def reference_for(doc, no_reference=False):
    """The reference applies to the product, clock and settings it was measured with."""
    ref = REFERENCE
    st = {**DEFAULT_SETTINGS, **doc.get("settings", {})}
    if not ref or no_reference or st["scale"] != 1 or st["kernel"] != "embedded" or st["hbm_mib"] != 16 or st["sram_kib"] != 256:
        return None
    if doc.get("card") != ref["card"] or doc.get("clock_mhz", [0])[0] != ref["clock_mhz"]:
        return None
    return ref


def report(doc, flag=None, no_reference=False):
    """The text report of a result document: (lines, flags {slot: [...]}, card-level verdicts {test: ok|off})."""
    lines = []
    clk = doc.get("clock_mhz", [0, 0])
    lines.append(f"card {doc.get('path', '?')}  PCI {doc.get('pci', '?')}  module {doc.get('module', '?')}  {doc.get('card', '')} ({doc.get('device_type', '?')})  "
                 f"clock {clk[0]}/{clk[1]} MHz  driver {doc.get('driver', '?')}")
    replaced = []
    b = doc.get("binning")
    if b:
        replaced, text = describe_binning(b["tpc_binning_mask"])
        lines.append(f"binning mask 0x{b['tpc_binning_mask']:x}  (fuse {b['fuse_version']})")
        lines.append(f"  -> {text}")
    else:
        lines.append(f"binning: not available ({doc.get('binning_error', 'not read')})")
    if "tpc_mask" in doc:
        lines.append(f"driver TPC mask 0x{doc['tpc_mask']:x} ({bin(doc['tpc_mask']).count('1')} cores enabled)")
    tests = doc.get("tests") or {}
    if not tests:
        return lines, {}, {}
    results = {n: {**r, "solo_us": {int(k): v for k, v in r["solo_us"].items()}, "all_us": {int(k): v for k, v in r["all_us"].items()}} for n, r in tests.items()}
    ref = reference_for(doc, no_reference)
    if flag is None:
        flag = 1.05 if ref else 1.10  # healthy cores: within 1.02 of their slot's reference, 0.94-1.06 of the card median
    names = list(results)
    cores = sorted(next(iter(results.values()))["solo_us"])

    def base(n, kind, i):
        """What a core's time is compared with: its slot's reference, else the card's median core."""
        if ref and n in ref["tests"]:
            return ref["tests"][n][kind][i]
        return statistics.median(results[n][kind + "_us"].values())

    lines.append("")
    lines.append("Each core's time in us; x = ratio to " + (f"the healthy reference for that slot ({ref['source']})" if ref else "this card's median core") + ".")
    lines.append("solo = the core runs alone; all = every core runs the same test at once.")
    lines.append(f"{'slot':4} {'core':12}" + "".join(f" {n + ' solo':>14} {n + ' all':>14}" for n in names))
    flags = {}
    for i in cores:
        row = f"{i:4} {tpc_name(i):12}"
        for n in names:
            for kind in ("solo", "all"):
                v = results[n][kind + "_us"][i]
                x = v / base(n, kind, i)
                row += f" {v:8.0f} {x:4.2f}x"
                if x > flag:
                    flags.setdefault(i, []).append(f"{n} {kind} {x:.2f}x")
        if i in replaced:
            row += "  <- spare core"
        lines.append(row)
    lines.append("")
    lines.append("Card level:")
    verdict = {}
    for n in names:
        r = results[n]
        ms = statistics.median(r["solo_us"].values())
        ma = statistics.median(r["all_us"].values())
        txt = f"  {n:9} median core {ms:7.0f} us alone, {ma:7.0f} us with all"
        if r["bytes_per_core"]:
            gs = r["bytes_per_core"] / (ms * 1e3)
            ga = sum(r["bytes_per_core"] / (v * 1e3) for v in r["all_us"].values())
            txt += f"; {gs:.0f} GB/s per core alone, {ga:.0f} GB/s all cores together"
            if r["buffer"] == "hbm":
                txt += f" ({100 * ga / HBM_SPEC_GBS:.0f}% of the {HBM_SPEC_GBS} GB/s HBM spec)"
        elif clk[0]:
            txt += f"; {ms * clk[0] / r['iterations']:.2f} clock cycles per loop iteration"
        if ref and n in ref["tests"]:
            rs = statistics.median(ref["tests"][n]["solo"])
            ra = statistics.median(ref["tests"][n]["all"])
            ok = 0.97 <= ms / rs <= 1.03 and 0.97 <= ma / ra <= 1.03
            verdict[n] = "ok" if ok else "off"
            txt += f"  [reference {rs:.0f}/{ra:.0f} us: " + ("OK" if ok else f"OFF {max(ms / rs, ma / ra):.2f}x") + "]"
        lines.append(txt)
    lines.append("")
    if flags:
        for i, f in sorted(flags.items()):
            comp = any(k.startswith(("vpu", "vlm")) for k in f)
            what = "compute or local memory slow" if comp else "slow path to memory, compute normal"
            sp = " (the spare core)" if i in replaced else ""
            lines.append(f"FLAG {tpc_name(i)}{sp}: " + ", ".join(f) + f" -> {what}")
    else:
        lines.append(f"No core over {flag:.2f}x in any test.")
    off = [n for n, v in verdict.items() if v == "off"]
    if off:
        lines.append("Card level off the reference (>3%): " + ", ".join(off) + ". Check the clock, power and temperature.")
    return lines, flags, verdict


def summarize(doc):
    """One line per card for the multi-card table."""
    b = doc.get("binning")
    if b:
        replaced, _ = describe_binning(b["tpc_binning_mask"])
        spare = ", ".join(tpc_name(i) for i in replaced) if replaced else "unused"
    else:
        spare = "?"
    status = doc.get("status", "?")
    if status == "flagged":
        parts = [f"{tpc_name(int(i))}: " + ", ".join(f) for i, f in sorted(doc.get("flags", {}).items(), key=lambda kv: int(kv[0]))]
        off = [n for n, v in doc.get("reference_verdict", {}).items() if v == "off"]
        if off:
            parts.append("card level off the reference: " + ", ".join(off))
        result = "FLAG " + "; ".join(parts)
    elif status == "ok":
        result = "ok"
    else:
        result = doc.get("error", status)
    return f"{doc.get('accel', '?'):>5}  {doc.get('pci', '?'):13} {str(doc.get('module', '?')):>6}  {spare:14} {result}"


def finish(doc, args):
    """Report a measured or loaded document; fills in flags, verdicts and status."""
    lines, flags, verdict = report(doc, args.flag, args.no_reference)
    if doc.get("tests"):
        doc["flags"] = {str(i): f for i, f in flags.items()}
        doc["reference_verdict"] = verdict
        doc["status"] = "flagged" if flags or "off" in verdict.values() else "ok"
    return lines


def measure(index, args, log):
    """The full check of one card: its result document."""
    kernel = load_kernel(args)
    card = Card(index)
    try:
        doc = {"tool": "gaudi2_tpc_diag", "version": __version__, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **card.describe()}
        doc["settings"] = {"repeats": args.repeats, "scale": args.scale, "hbm_mib": args.hbm_mib, "sram_kib": args.sram_kib, "kernel": kernel["kind"]}
        try:
            doc["binning"] = read_binning(card.fd)
        except DriverError as e:
            doc["binning"], doc["binning_error"] = None, str(e)
        log(f"accel{index}: kernel {len(kernel['text'])} B ({kernel['origin']})")
        bench = Bench(card, kernel, args.hbm_mib << 20 >> 8, args.sram_kib << 10 >> 8)
        t0 = time.time()
        results = run_tests(bench, args.tests, args.repeats, args.scale, lambda m: log(f"accel{index}: {m}"))
        doc["test_seconds"] = round(time.time() - t0, 2)
        doc["tests"] = {n: {**r, "solo_us": {str(i): v for i, v in r["solo_us"].items()}, "all_us": {str(i): v for i, v in r["all_us"].items()}} for n, r in results.items()}
    finally:
        card.close()
    return doc


def binning_only(index):
    """Binning through the control device (no card lock): a result document without tests."""
    dtype = check_gaudi2(index)
    pci = os.path.basename(os.path.realpath(f"/sys/class/accel/accel{index}/device"))
    want = sysfs(index, "module_id")
    doc = {"tool": "gaudi2_tpc_diag", "version": __version__, "accel": index, "path": f"/dev/accel/accel{index}", "pci": pci,
           "device_type": dtype, "driver": sysfs(index, "driver_ver") or "?"}
    # control device N belongs to accel N; the module id confirms it (else search the others)
    names = sorted((f for f in os.listdir("/dev/accel") if f.startswith("accel_controlD")), key=lambda f: f != f"accel_controlD{index}")
    for name in names:
        try:
            fd = os.open(f"/dev/accel/{name}", os.O_RDWR | os.O_CLOEXEC)
        except OSError:
            continue
        try:
            hw = info(fd, INFO_HW_IP_INFO, 304)
            module = struct.unpack_from("<I", hw, 36)[0]
            if want is not None and str(module) != want:
                continue
            doc["module"] = module
            doc["card"] = hw[200:216].split(b"\0")[0].decode(errors="replace")
            doc["tpc_mask"] = struct.unpack_from("<Q", hw, 216)[0] & ((1 << TPC_COUNT) - 1)
            try:
                doc["binning"] = read_binning(fd)
            except DriverError as e:
                doc["binning"], doc["binning_error"] = None, str(e)
            return doc
        finally:
            os.close(fd)
    doc["binning"], doc["binning_error"] = None, "no control device answered for this card"
    return doc


def resolve(specs):
    """accel indices for the arguments: all, N, accelN, /dev/accel/accelN or a PCI address."""
    present = sorted(int(f[5:]) for f in os.listdir("/sys/class/accel") if f.startswith("accel") and f[5:].isdigit()) if os.path.isdir("/sys/class/accel") else []
    out = []
    for spec in specs:
        if spec == "all":
            out += [i for i in present if (sysfs(i, "device_type") or "").upper().startswith("GAUDI2")]
            continue
        tail = spec.rsplit("accel", 1)[-1]
        if tail.isdigit():
            out.append(int(tail))
            continue
        pci = [i for i in present if os.path.basename(os.path.realpath(f"/sys/class/accel/accel{i}/device")).endswith(spec.lower())]
        if len(pci) != 1:
            raise DriverError(f"{spec}: not a card (want all, N, /dev/accel/accelN or a PCI address like 0000:4e:00.0)")
        out += pci
    seen = set()
    return [i for i in out if not (i in seen or seen.add(i))]


def child_args(args):
    a = ["--tests", ",".join(args.tests), "--repeats", str(args.repeats), "--scale", str(args.scale), "--hbm-mib", str(args.hbm_mib), "--sram-kib", str(args.sram_kib)]
    if args.flag is not None:
        a += ["--flag", str(args.flag)]
    if args.no_reference:
        a.append("--no-reference")
    if args.compile:
        a.append("--compile")
    if args.kernel_elf:
        a += ["--kernel-elf", os.path.abspath(args.kernel_elf)]
    return a


def run_many(indices, args, log):
    """Each card in its own process (parallel up to --jobs); full reports with --verbose, then a table."""
    out_dir = args.out_dir or tempfile.mkdtemp(prefix="gaudi2_tpc_diag.")
    os.makedirs(out_dir, exist_ok=True)
    jobs = args.jobs or len(indices)
    pending, running, docs = list(indices), {}, {}
    while pending or running:
        while pending and len(running) < jobs:
            i = pending.pop(0)
            js, txt, err = (os.path.join(out_dir, f"accel{i}.{ext}") for ext in ("json", "txt", "log"))
            cmd = [sys.executable, os.path.abspath(__file__), str(i), "--json", js] + child_args(args)
            with open(txt, "w") as o, open(err, "w") as e:
                running[i] = subprocess.Popen(cmd, stdout=o, stderr=e)
            log(f"accel{i}: started")
        time.sleep(0.2)
        for i, p in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[i]
            js, err = os.path.join(out_dir, f"accel{i}.json"), os.path.join(out_dir, f"accel{i}.log")
            if rc in (0, 1) and os.path.exists(js):
                with open(js) as f:
                    docs[i] = json.load(f)
            elif rc == 3:
                docs[i] = binning_only(i)
                docs[i]["status"], docs[i]["error"] = "busy", "busy: in use by another process, timing skipped"
            else:
                with open(err) as f:
                    tail = [ln for ln in f.read().splitlines() if ln.strip()][-1:] or [f"exit status {rc}"]
                docs[i] = {"accel": i, "pci": os.path.basename(os.path.realpath(f"/sys/class/accel/accel{i}/device")), "status": "error", "error": "error: " + tail[0]}
            log(f"accel{i}: {docs[i].get('status')}")
    if args.verbose:
        for i in indices:
            if docs[i].get("tests"):
                print("\n".join(finish(docs[i], args)))
                print()
    print(f"{'accel':>5}  {'PCI':13} {'module':>6}  {'spare serves':14} result")
    for i in indices:
        print(summarize(docs[i]))
    print(f"\nfull reports and JSON: {out_dir}")
    st = [docs[i].get("status") for i in indices]
    return 2 if "error" in st else 1 if "flagged" in st else 3 if "busy" in st else 0


def show(path, args):
    with open(path) as f:
        doc = json.load(f)
    print("\n".join(finish(doc, args)))
    return {"ok": 0, "flagged": 1}.get(doc.get("status", ""), 0)


def main(argv=None):
    doc = __doc__ or ""
    ap = argparse.ArgumentParser(prog="gaudi2_tpc_diag", description=doc.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=doc.split("\n", 1)[-1])
    ap.add_argument("devices", nargs="*", help="all, N, /dev/accel/accelN or a PCI address (several allowed)")
    ap.add_argument("--binning", action="store_true", help="only read the factory binning (no card lock, works while cards are busy)")
    ap.add_argument("--show", metavar="JSON", help="print the report of a saved result")
    ap.add_argument("--json", help="one card: write every number to this file")
    ap.add_argument("--out-dir", help="several cards: keep each card's report and JSON here (default: a new temporary directory)")
    ap.add_argument("--jobs", type=int, help="several cards: how many to test at once (default: all)")
    ap.add_argument("-v", "--verbose", action="store_true", help="several cards: print each card's full report before the table")
    ap.add_argument("--tests", default=",".join(TESTS), help="comma list of: " + ", ".join(TESTS))
    ap.add_argument("--repeats", type=int, default=DEFAULT_SETTINGS["repeats"], help="runs per measurement, the median is kept (3)")
    ap.add_argument("--scale", type=float, default=DEFAULT_SETTINGS["scale"], help="multiply every test's work (the reference needs 1)")
    ap.add_argument("--hbm-mib", type=int, default=DEFAULT_SETTINGS["hbm_mib"], help="HBM slab per core, MiB (16)")
    ap.add_argument("--sram-kib", type=int, default=DEFAULT_SETTINGS["sram_kib"], help="SRAM slab per core, KiB (256)")
    ap.add_argument("--flag", type=float, help="flag a core this much slower than its comparison (default 1.05 against the reference, 1.10 against the card median)")
    ap.add_argument("--no-reference", action="store_true", help="compare with the card's median core, not the reference")
    ap.add_argument("--compile", action="store_true", help="rebuild the TPC program from the embedded source with tpc-clang")
    ap.add_argument("--kernel-elf", help="use this TPC object instead of the embedded one")
    ap.add_argument("--print-kernel", action="store_true", help="print the embedded TPC-C source and exit")
    ap.add_argument("--version", action="version", version=f"gaudi2_tpc_diag {__version__} (tested: {TESTED})")
    args = ap.parse_args(argv)
    if args.print_kernel:
        print(KERNEL_SOURCE)
        return 0
    if args.show:
        return show(args.show, args)
    if not args.devices:
        ap.error("name a card (all, N, /dev/accel/accelN or a PCI address), or --show a saved result")
    args.tests = [t.strip() for t in args.tests.split(",") if t.strip()]
    for t in args.tests:
        if t not in TESTS:
            ap.error(f"unknown test {t}")
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    indices = resolve(args.devices)
    if not indices:
        raise DriverError("no Gaudi2 card found (is the habanalabs driver loaded?)")

    if args.binning:
        for i in indices:
            d = binning_only(i)
            b = d.get("binning")
            text = describe_binning(b["tpc_binning_mask"])[1] if b else f"binning not available ({d.get('binning_error')})"
            mask = f"0x{b['tpc_binning_mask']:x}" if b else "?"
            print(f"accel{i}  PCI {d['pci']}  module {d.get('module', '?')}  {d.get('card', '')}  binning mask {mask}")
            print(f"  -> {text}")
            if args.json and len(indices) == 1:
                with open(args.json, "w") as f:
                    json.dump(d, f, indent=1)
        return 0

    if len(indices) > 1:
        return run_many(indices, args, log)

    i = indices[0]
    try:
        doc = measure(i, args, log)
    except BusyError as e:
        log(f"{e}: timing skipped, binning only")
        doc = binning_only(i)
        print("\n".join(finish(doc, args)))
        print(f"\nTiming skipped: {e}.")
        return 3
    lines = finish(doc, args)
    print("\n".join(lines))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(doc, f, indent=1)
    return 1 if doc["status"] == "flagged" else 0


def cli():
    try:
        sys.exit(main())
    except DriverError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    cli()
