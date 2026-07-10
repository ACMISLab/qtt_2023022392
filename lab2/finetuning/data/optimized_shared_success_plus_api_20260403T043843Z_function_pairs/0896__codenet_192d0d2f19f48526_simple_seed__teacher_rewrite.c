/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0896
 * Dataset record id: teacher::codenet_192d0d2f19f48526_simple_seed::grounded_direct_v1
 * sample_id: codenet_192d0d2f19f48526_simple_seed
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
int expand_step(int x, int y, int n, const char *s, int *book) {
    int added = 0;
    int base = x * n + y;
    for (int i = 0; i < 4; i++) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        int idx = nx * n + ny;
        if (nx >= 0 && nx < n && ny >= 0 && ny < n && s[idx] != 'X' && book[idx] == -1) {
            book[idx] = book[base] + 1;
            added++;
        }
    }
    return added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_step(int x, int y, int n, const char *s, int *book)
{
    int base = x * n + y;
    const int32_t dx_arr[4] = { 1, -1, 0, 0 };
    const int32_t dy_arr[4] = { 0, 0, 1, -1 };

    const size_t vl = __riscv_vsetvl_e32m1(4);
    const vint32m1_t vdx = __riscv_vle32_v_i32m1(dx_arr, vl);
    const vint32m1_t vdy = __riscv_vle32_v_i32m1(dy_arr, vl);

    const vint32m1_t vnx = __riscv_vadd_vx_i32m1(vdx, (int32_t)x, vl);
    const vint32m1_t vny = __riscv_vadd_vx_i32m1(vdy, (int32_t)y, vl);

    const vbool32_t mx0 = __riscv_vmsge_vx_i32m1_b32(vnx, 0, vl);
    const vbool32_t mx1 = __riscv_vmslt_vx_i32m1_b32(vnx, (int32_t)n, vl);
    const vbool32_t my0 = __riscv_vmsge_vx_i32m1_b32(vny, 0, vl);
    const vbool32_t my1 = __riscv_vmslt_vx_i32m1_b32(vny, (int32_t)n, vl);

    const vbool32_t minb_x = __riscv_vmand_mm_b32(mx0, mx1, vl);
    const vbool32_t minb_y = __riscv_vmand_mm_b32(my0, my1, vl);
    const vbool32_t minb = __riscv_vmand_mm_b32(minb_x, minb_y, vl);

    const vint32m1_t vidx_i = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vnx, (int32_t)n, vl), vny, vl);
    const vuint32m1_t vidx_u = __riscv_vreinterpret_v_i32m1_u32m1(vidx_i);
    const vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vl);
    const vuint32m1_t vidx_safe = __riscv_vmerge_vvm_u32m1(vzero_u, vidx_u, minb, vl);

    const vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx_safe, 2, vl);
    const vint32m1_t vbook = __riscv_vluxei32_v_i32m1((const int32_t *)book, voff, vl);
    const vuint8mf4_t vs = __riscv_vluxei32_v_u8mf4((const uint8_t *)s, vidx_safe, vl);

    const vbool32_t m_notX = __riscv_vmsne_vx_u8mf4_b32(vs, (uint8_t)'X', vl);
    const vbool32_t m_free = __riscv_vmseq_vx_i32m1_b32(vbook, (int32_t)-1, vl);
    vbool32_t m_ok = __riscv_vmand_mm_b32(minb, m_notX, vl);
    m_ok = __riscv_vmand_mm_b32(m_ok, m_free, vl);

    const int32_t newval = (int32_t)book[base] + 1;
    const vint32m1_t vnew = __riscv_vmv_v_x_i32m1(newval, vl);
    __riscv_vsuxei32_v_i32m1_m(m_ok, (int32_t *)book, voff, vnew, vl);

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, m_ok, vl);
    const vint32m1_t vacc = __riscv_vadd_vv_i32m1(vzero, vone, vl);

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t added = 0;
    __riscv_vse32_v_i32m1(&added, vred, 1);
    return (int)added;
}
