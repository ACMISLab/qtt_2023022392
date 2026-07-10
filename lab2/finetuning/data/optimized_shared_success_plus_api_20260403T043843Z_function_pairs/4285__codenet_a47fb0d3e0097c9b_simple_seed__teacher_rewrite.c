/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4285
 * Dataset record id: teacher::codenet_a47fb0d3e0097c9b_simple_seed::grounded_direct_v1
 * sample_id: codenet_a47fb0d3e0097c9b_simple_seed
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
int update_minx_with_sum(const int *s, int p, int minx) {
    int sum = 0;
    for (int l = 0; l < p; l++) {
        sum += s[l];
    }
    minx = (minx < sum) ? minx : sum;
    return minx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_minx_with_sum(const int *s, int p, int minx)
{
    if (p <= 0) {
        int sum = 0;
        return (minx < sum) ? minx : sum;
    }

    size_t n = (size_t)p;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= n; i += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(s + i, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }
    if (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(s + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vrsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vrsum);

    return (minx < sum) ? minx : sum;
}
