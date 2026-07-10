/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2118
 * Dataset record id: teacher::codenet_4c987dd49d52e1b5_simple_seed::grounded_direct_v1
 * sample_id: codenet_4c987dd49d52e1b5_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int helper(int *g, int r, int c, int rr) {
    if (rr == r) return 0;
    int ans = 0;
    for (int i = 0; i < c; ++i) {
        int idx = rr * c + i;
        g[idx] = 1 - g[idx];
        ans += g[idx];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int helper(int *g, int r, int c, int rr)
{
    if (rr == r) return 0;
    if (c <= 0) return 0;
    int base = rr * c;

    size_t count = (size_t)c;
    size_t vl = __riscv_vsetvl_e32m1(count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    for (size_t i = 0; i < count; i += vl) {
        size_t remaining = count - i;
        vbool32_t m_active =
            __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

        int32_t *p = (int32_t *)(g + base + (int)i);
        vint32m1_t x = __riscv_vle32_v_i32m1_m(m_active, p, vl);
        vint32m1_t y = __riscv_vsub_vv_i32m1(vone, x, vl);
        __riscv_vse32_v_i32m1_m(m_active, p, y, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m_active, vacc, y, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
