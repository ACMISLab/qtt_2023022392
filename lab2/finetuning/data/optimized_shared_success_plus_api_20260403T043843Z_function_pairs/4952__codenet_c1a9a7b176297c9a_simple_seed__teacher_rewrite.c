/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4952
 * Dataset record id: teacher::codenet_c1a9a7b176297c9a_simple_seed::grounded_direct_v1
 * sample_id: codenet_c1a9a7b176297c9a_simple_seed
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
int compute_day_offset(int day, int Y, int M, int D, const int *month_bias) {
    day -= D;
    for (int m = 1; m <= M - 1; ++m) {
        int delta = (Y % 3 == 0) ? 20 : ((m % 2 == 1) ? 20 : 19);
        day -= delta + *(month_bias + m);
    }
    return day;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_day_offset(int day, int Y, int M, int D, const int *month_bias)
{
    day -= D;

    int n = M - 1;
    if (n <= 0) return day;

    int delta_sum;
    if (Y % 3 == 0) {
        delta_sum = 20 * n;
    } else {
        int odds = (n + 1) >> 1;
        int evens = n >> 1;
        delta_sum = 20 * odds + 19 * evens;
    }

    const int32_t *mb = (const int32_t *)month_bias;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i <= n; ) {
        size_t rem = (size_t)(n - i + 1);
        size_t vl = rem < vlmax ? rem : vlmax;
        vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)vl, vlmax);

        vint32m1_t vb = __riscv_vle32_v_i32m1_m(m_act, mb + i, vlmax);
        vacc = __riscv_vadd_vv_i32m1_m(m_act, vacc, vb, vlmax);

        i += (int)vl;
    }

    vint32m1_t vreduced =
        __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int bias_sum = (int)__riscv_vmv_x_s_i32m1_i32(vreduced);

    day -= (delta_sum + bias_sum);
    return day;
}
