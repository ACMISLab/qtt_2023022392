/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0953
 * Dataset record id: teacher::codenet_1e18d8581672600b_simple_seed::grounded_direct_v1
 * sample_id: codenet_1e18d8581672600b_simple_seed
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
int relax_neighbors4(const char *town, int *d, int h, int w, int p) {
    int py = p / w;
    int px = p - py * w;
    int base = d[p];
    int updated = 0;
    for (int i = 0; i < 4; ++i) {
        int ny = py + (i == 1) - (i == 0);
        int nx = px + (i == 3) - (i == 2);
        if ((unsigned)ny < (unsigned)h && (unsigned)nx < (unsigned)w) {
            int idx = ny * w + nx;
            if (town[idx] != 'X' && d[idx] == -1) {
                d[idx] = base + 1;
                ++updated;
            }
        }
    }
    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_neighbors4(const char *town, int *d, int h, int w, int p)
{
    int py = p / w;
    int px = p - py * w;
    int base = d[p];

    const int32_t dy_arr[4] = { -1, 1, 0, 0 };
    const int32_t dx_arr[4] = { 0, 0, -1, 1 };

    const size_t vl = __riscv_vsetvl_e32m1(4);
    const vint32m1_t vdy = __riscv_vle32_v_i32m1(dy_arr, vl);
    const vint32m1_t vdx = __riscv_vle32_v_i32m1(dx_arr, vl);

    const vint32m1_t vny = __riscv_vadd_vx_i32m1(vdy, (int32_t)py, vl);
    const vint32m1_t vnx = __riscv_vadd_vx_i32m1(vdx, (int32_t)px, vl);

    const vbool32_t my0 = __riscv_vmsge_vx_i32m1_b32(vny, 0, vl);
    const vbool32_t my1 = __riscv_vmslt_vx_i32m1_b32(vny, (int32_t)h, vl);
    const vbool32_t mx0 = __riscv_vmsge_vx_i32m1_b32(vnx, 0, vl);
    const vbool32_t mx1 = __riscv_vmslt_vx_i32m1_b32(vnx, (int32_t)w, vl);

    const vbool32_t minb_y = __riscv_vmand_mm_b32(my0, my1, vl);
    const vbool32_t minb_x = __riscv_vmand_mm_b32(mx0, mx1, vl);
    const vbool32_t minb = __riscv_vmand_mm_b32(minb_x, minb_y, vl);

    const vint32m1_t vidx_i = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vny, (int32_t)w, vl), vnx, vl);
    const vuint32m1_t vidx_u = __riscv_vreinterpret_v_i32m1_u32m1(vidx_i);
    const vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vl);
    const vuint32m1_t vidx_safe = __riscv_vmerge_vvm_u32m1(vzero_u, vidx_u, minb, vl);

    const vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx_safe, 2, vl);
    const vint32m1_t vd = __riscv_vluxei32_v_i32m1((const int32_t *)d, voff, vl);
    const vuint8mf4_t vt = __riscv_vluxei32_v_u8mf4((const uint8_t *)town, vidx_safe, vl);

    const vbool32_t m_notX = __riscv_vmsne_vx_u8mf4_b32(vt, (uint8_t)'X', vl);
    const vbool32_t m_free = __riscv_vmseq_vx_i32m1_b32(vd, (int32_t)-1, vl);
    vbool32_t m_ok = __riscv_vmand_mm_b32(minb, m_notX, vl);
    m_ok = __riscv_vmand_mm_b32(m_ok, m_free, vl);

    const int32_t newval = (int32_t)base + 1;
    const vint32m1_t vnew = __riscv_vmv_v_x_i32m1(newval, vl);
    __riscv_vsuxei32_v_i32m1_m(m_ok, (int32_t *)d, voff, vnew, vl);

    return (int)__riscv_vcpop_m_b32(m_ok, vl);
}
