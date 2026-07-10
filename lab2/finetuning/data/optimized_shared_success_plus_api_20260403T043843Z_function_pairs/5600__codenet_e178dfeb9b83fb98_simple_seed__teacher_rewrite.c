/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5600
 * Dataset record id: teacher::codenet_e178dfeb9b83fb98_simple_seed::grounded_direct_v1
 * sample_id: codenet_e178dfeb9b83fb98_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int expand_frontier_step(const char *map, int *d, int n, int x, int y, int k) {
    int i;
    int base = d[x * n + y];
    char target = (char)('0' + k + 1);
    for (i = 0; i < 4; ++i) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        if (nx >= 0 && nx < n && ny >= 0 && ny < n) {
            int idx = nx * n + ny;
            if (d[idx] < 0) {
                d[idx] = base + 1;
                if (map[idx] == target) {
                    return d[idx];
                }
            }
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_frontier_step(const char *map, int *d, int n, int x, int y, int k)
{
    int base = d[x * n + y];
    int new_val = base + 1;
    char target = (char)('0' + k + 1);

    const int32_t dx[4] = { 1, -1, 0, 0 };
    const int32_t dy[4] = { 0, 0, 1, -1 };

    int idx = 0;
    while (idx < 4) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(4 - idx));

        vint32m4_t vdx = __riscv_vle32_v_i32m4(dx + idx, vl);
        vint32m4_t vdy = __riscv_vle32_v_i32m4(dy + idx, vl);

        vint32m4_t vnx = __riscv_vadd_vx_i32m4(vdx, (int32_t)x, vl);
        vint32m4_t vny = __riscv_vadd_vx_i32m4(vdy, (int32_t)y, vl);

        vbool8_t m = __riscv_vmsge_vx_i32m4_b8(vnx, 0, vl);
        m = __riscv_vmand_mm_b8(m, __riscv_vmslt_vx_i32m4_b8(vnx, n, vl), vl);
        m = __riscv_vmand_mm_b8(m, __riscv_vmsge_vx_i32m4_b8(vny, 0, vl), vl);
        m = __riscv_vmand_mm_b8(m, __riscv_vmslt_vx_i32m4_b8(vny, n, vl), vl);

        vint32m4_t vpos =
            __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(vnx, (int32_t)n, vl), vny, vl);
        vuint32m4_t vpos_u = __riscv_vreinterpret_v_i32m4_u32m4(vpos);
        vuint32m4_t voff = __riscv_vmul_vx_u32m4(vpos_u, (uint32_t)sizeof(int32_t), vl);

        vint32m4_t vd = __riscv_vloxei32_v_i32m4_m(m, (const int32_t *)d, voff, vl);
        vbool8_t mneg = __riscv_vmslt_vx_i32m4_b8(vd, 0, vl);
        vbool8_t mupd = __riscv_vmand_mm_b8(m, mneg, vl);

        vint8m1_t vmap = __riscv_vloxei32_v_i8m1_m(mupd, (const int8_t *)map, vpos_u, vl);
        vbool8_t mhit = __riscv_vmseq_vx_i8m1_b8(vmap, (int8_t)target, vl);
        mhit = __riscv_vmand_mm_b8(mhit, mupd, vl);

        long first = __riscv_vfirst_m_b8(mhit, vl);
        if (first >= 0) {
            vuint32m4_t vlane = __riscv_vid_v_u32m4(vl);
            vint32m4_t vlane_i = __riscv_vreinterpret_v_u32m4_i32m4(vlane);
            vbool8_t mprefix = __riscv_vmsle_vx_i32m4_b8(vlane_i, (int32_t)first, vl);
            vbool8_t mstore = __riscv_vmand_mm_b8(mupd, mprefix, vl);

            __riscv_vsoxei32_v_i32m4_m(
                mstore, (int32_t *)d, voff, __riscv_vmv_v_x_i32m4((int32_t)new_val, vl), vl);
            return new_val;
        }

        __riscv_vsoxei32_v_i32m4_m(
            mupd, (int32_t *)d, voff, __riscv_vmv_v_x_i32m4((int32_t)new_val, vl), vl);

        idx += (int)vl;
    }

    return -1;
}
