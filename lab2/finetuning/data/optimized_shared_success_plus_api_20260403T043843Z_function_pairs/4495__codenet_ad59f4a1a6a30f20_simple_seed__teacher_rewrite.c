/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4495
 * Dataset record id: teacher::codenet_ad59f4a1a6a30f20_simple_seed::grounded_direct_v1
 * sample_id: codenet_ad59f4a1a6a30f20_simple_seed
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
int simple_seed_func(const int *s0, const int *s1, int n, int m, int x, int y) {
    int s1_sum = 0;
    int s2_sum = 0;
    for (int i = 0; i < n; ++i) {
        s1_sum += (i == x) ? s1[y] : s0[i];
    }
    for (int i = 0; i < m; ++i) {
        s2_sum += s1[i];
    }
    return s1_sum + s2_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_func(const int *s0, const int *s1, int n, int m, int x, int y)
{
    int s1_sum = 0;
    int s2_sum = 0;

    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(s0 + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        s1_sum = __riscv_vmv_x_s_i32m1_i32(vred);

        if (x >= 0 && x < n) {
            s1_sum += s1[y] - s0[x];
        }
    }

    if (m > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < m) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(s1 + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        s2_sum = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return s1_sum + s2_sum;
}
