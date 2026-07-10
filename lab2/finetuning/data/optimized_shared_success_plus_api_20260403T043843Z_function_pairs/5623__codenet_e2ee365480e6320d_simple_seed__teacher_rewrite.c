/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5623
 * Dataset record id: teacher::codenet_e2ee365480e6320d_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2ee365480e6320d_simple_seed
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
int relax_frontier_cell(const char *map, int *d, int n, int m, int pidx)
{
    int base = d[pidx];
    int px = pidx / m;
    int py = pidx % m;
    int pushed = 0;
    int k;
    for (k = 0; k < 4; ++k) {
        int x = px + (k == 0 ? -1 : (k == 1 ? 1 : 0));
        int y = py + (k == 2 ? -1 : (k == 3 ? 1 : 0));
        if (x >= 0 && x < n && y >= 0 && y < m) {
            int idx = x * m + y;
            if (map[idx] != 'X' && d[idx] == 2147483647) {
                d[idx] = base + 1;
                ++pushed;
            }
        }
    }
    return pushed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_frontier_cell(const char *map, int *d, int n, int m, int pidx)
{
    int base = d[pidx];
    int px = pidx / m;
    int py = pidx % m;
    int pushed;

    const int32_t dx[4] = { -1, 1, 0, 0 };
    const int32_t dy[4] = { 0, 0, -1, 1 };

    size_t vl = __riscv_vsetvl_e32m1(4);

    vint32m1_t vdx = __riscv_vle32_v_i32m1(dx, vl);
    vint32m1_t vdy = __riscv_vle32_v_i32m1(dy, vl);
    vint32m1_t vx = __riscv_vadd_vx_i32m1(vdx, (int32_t)px, vl);
    vint32m1_t vy = __riscv_vadd_vx_i32m1(vdy, (int32_t)py, vl);

    vbool32_t mask_x_ge0 = __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(vx, 0, vl), vl);
    vbool32_t mask_x_lt_n = __riscv_vmslt_vx_i32m1_b32(vx, n, vl);
    vbool32_t mask_y_ge0 = __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(vy, 0, vl), vl);
    vbool32_t mask_y_lt_m = __riscv_vmslt_vx_i32m1_b32(vy, m, vl);

    vbool32_t mask_inbounds = __riscv_vmand_mm_b32(mask_x_ge0, mask_x_lt_n, vl);
    mask_inbounds = __riscv_vmand_mm_b32(mask_inbounds, mask_y_ge0, vl);
    mask_inbounds = __riscv_vmand_mm_b32(mask_inbounds, mask_y_lt_m, vl);

    vint32m1_t vxm = __riscv_vmul_vx_i32m1(vx, (int32_t)m, vl);
    vint32m1_t vidx = __riscv_vadd_vv_i32m1(vxm, vy, vl);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t safe_idx = __riscv_vmerge_vvm_i32m1(vzero, vidx, mask_inbounds, vl);
    vint32m1_t safe_off = __riscv_vmul_vx_i32m1(safe_idx, 4, vl);

    uint32_t idx_u32_arr[4];
    uint32_t off_u32_arr[4];
    __riscv_vse32_v_i32m1((int32_t *)idx_u32_arr, safe_idx, vl);
    __riscv_vse32_v_i32m1((int32_t *)off_u32_arr, safe_off, vl);
    vuint32m1_t idx_u32 = __riscv_vle32_v_u32m1(idx_u32_arr, vl);
    vuint32m1_t off_u32 = __riscv_vle32_v_u32m1(off_u32_arr, vl);

    size_t vl8 = __riscv_vsetvl_e8mf4(vl);
    (void)vl8;
    vuint8mf4_t vmap = __riscv_vluxei32_v_u8mf4((const uint8_t *)map, idx_u32, vl);
    vbool32_t mask_map_ok = __riscv_vmsne_vx_u8mf4_b32(vmap, (uint8_t)'X', vl);

    vl = __riscv_vsetvl_e32m1(vl);
    vint32m1_t vd = __riscv_vluxei32_v_i32m1((const int32_t *)d, off_u32, vl);
    vbool32_t mask_free = __riscv_vmseq_vx_i32m1_b32(vd, 2147483647, vl);

    vbool32_t mask_update = __riscv_vmand_mm_b32(mask_inbounds, mask_map_ok, vl);
    mask_update = __riscv_vmand_mm_b32(mask_update, mask_free, vl);

    vint32m1_t vnew = __riscv_vmv_v_x_i32m1((int32_t)(base + 1), vl);
    __riscv_vsuxei32_v_i32m1_m(mask_update, (int32_t *)d, off_u32, vnew, vl);

    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vflags = __riscv_vmerge_vvm_i32m1(vzero, vone, mask_update, vl);
    vint32m1_t vcount = __riscv_vredsum_vs_i32m1_i32m1(vflags, vzero, vl);

    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vcount, (size_t)1);
    pushed = (int)tmp[0];

    return pushed;
}
