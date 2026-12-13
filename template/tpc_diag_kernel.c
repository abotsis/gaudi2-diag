// Gaudi2 per-TPC diagnostic kernel. One index-space member per TPC: member j = the TPC's slot.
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
