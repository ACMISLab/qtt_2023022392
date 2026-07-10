/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5355
 * Dataset record id: teacher::codenet_d51e2a7232b0afbd_simple_seed::grounded_direct_v1
 * sample_id: codenet_d51e2a7232b0afbd_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int relax_neighbors_once(int h, int w, const char *field, int *dist, int row, int col) {
    int base = dist[row * w + col];
    int k = 0;
    int updated = 0;
    while (k < 4) {
        int nr = row + (k == 0) - (k == 2);
        int nc = col + (k == 1) - (k == 3);
        if (nr >= 0 && nr < h && nc >= 0 && nc < w) {
            int idx = nr * w + nc;
            if (field[idx] != 'X' && dist[idx] < 0) {
                dist[idx] = base + 1;
                ++updated;
            }
        }
        ++k;
    }
    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_neighbors_once(int h, int w, const char *field, int *dist, int row, int col)
{
    int base_idx = row * w + col;
    int base = dist[base_idx];

    const uint32_t dr[4] = {1u, 0u, (uint32_t)-1, 0u};
    const uint32_t dc[4] = {0u, 1u, 0u, (uint32_t)-1};

    size_t vl = __riscv_vsetvl_e32m4(4);
    vuint32m4_t vrow = __riscv_vmv_v_x_u32m4((uint32_t)row, vl);
    vuint32m4_t vcol = __riscv_vmv_v_x_u32m4((uint32_t)col, vl);
    vuint32m4_t vdr = __riscv_vle32_v_u32m4(dr, vl);
    vuint32m4_t vdc = __riscv_vle32_v_u32m4(dc, vl);

    vuint32m4_t vnr = __riscv_vadd_vv_u32m4(vrow, vdr, vl);
    vuint32m4_t vnc = __riscv_vadd_vv_u32m4(vcol, vdc, vl);

    vbool8_t mr = __riscv_vmsltu_vx_u32m4_b8(vnr, (uint32_t)h, vl);
    vbool8_t mc = __riscv_vmsltu_vx_u32m4_b8(vnc, (uint32_t)w, vl);
    vbool8_t minb = __riscv_vmand_mm_b8(mr, mc, vl);

    vuint32m4_t vidx = __riscv_vmul_vx_u32m4(vnr, (uint32_t)w, vl);
    vidx = __riscv_vadd_vv_u32m4(vidx, vnc, vl);

    vbool8_t minb_not = __riscv_vmnot_m_b8(minb, vl);
    vidx = __riscv_vmerge_vxm_u32m4(vidx, (uint32_t)base_idx, minb_not, vl);

    size_t vl8 = __riscv_vsetvl_e8m1(4);
    vuint8m1_t vch = __riscv_vluxei32_v_u8m1((const uint8_t *)field, vidx, vl8);
    vbool8_t mopen = __riscv_vmsne_vx_u8m1_b8(vch, (uint8_t)'X', vl8);

    vl = __riscv_vsetvl_e32m4(4);
    vuint32m4_t voff = __riscv_vsll_vx_u32m4(vidx, 2, vl);
    vint32m4_t vdist = __riscv_vluxei32_v_i32m4((const int32_t *)dist, voff, vl);
    vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(vdist, 0, vl);

    vbool8_t mupd = __riscv_vmand_mm_b8(minb, mopen, vl);
    mupd = __riscv_vmand_mm_b8(mupd, mneg, vl);

    vint32m4_t vnew = __riscv_vmv_v_x_i32m4((int32_t)(base + 1), vl);
    __riscv_vsuxei32_v_i32m4_m(mupd, (int32_t *)dist, voff, vnew, vl);

    return (int)__riscv_vcpop_m_b8(mupd, vl);
}
