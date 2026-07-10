/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2301
 * Dataset record id: teacher::codenet_53742059dfa8611b_simple_seed::grounded_direct_v1
 * sample_id: codenet_53742059dfa8611b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int sum_and_clear_row_range(int *restrict t, int width, int y, int x, int tx) {
    if (tx - x < 3) return 0;

    int res = 0;
    int base = y * width;
    for (int j = x; j < tx; ++j) {
        int idx = base + j;
        int v = t[idx];
        res += v;
        t[idx] = 0;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_and_clear_row_range(int *restrict t, int width, int y, int x, int tx)
{
    if (tx - x < 3) {
        return 0;
    }

    int base = y * width;
    int n = tx - x;
    int32_t *p = (int32_t *)t + (ptrdiff_t)base + (ptrdiff_t)x;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (ptrdiff_t i = 0; i < (ptrdiff_t)n; i += (ptrdiff_t)vlmax) {
        size_t remaining = (size_t)((ptrdiff_t)n - i);
        vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vint32m1_t v = __riscv_vle32_v_i32m1_m(m_act, p + i, vlmax);
        vacc = __riscv_vadd_vv_i32m1_m(m_act, vacc, v, vlmax);
        __riscv_vse32_v_i32m1_m(m_act, p + i, vzero, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t res = 0;
    __riscv_vse32_v_i32m1(&res, vred, 1);
    return (int)res;
}
