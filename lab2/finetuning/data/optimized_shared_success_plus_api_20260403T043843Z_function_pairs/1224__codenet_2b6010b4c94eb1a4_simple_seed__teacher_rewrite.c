/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1224
 * Dataset record id: teacher::codenet_2b6010b4c94eb1a4_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b6010b4c94eb1a4_simple_seed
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
int sums_match(const int *restrict T, int n, const int *restrict H, int m) {
    int T_sum = 0;
    int H_sum = 0;

    for (int i = 0; i < n; ++i) {
        T_sum += T[i];
    }
    for (int i = 0; i < m; ++i) {
        H_sum += H[i];
    }

    return (H_sum == T_sum) ? 0 : 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sums_match(const int *restrict T, int n, const int *restrict H, int m)
{
    int32_t T_sum = 0;
    int32_t H_sum = 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);

    if (n > 0) {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        int i = 0;
        while (i < n) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(T + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += (int)vl;
        }
        const vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        T_sum = __riscv_vmv_x_s_i32m1_i32(r);
    }

    if (m > 0) {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        int i = 0;
        while (i < m) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
            const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(H + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += (int)vl;
        }
        const vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        H_sum = __riscv_vmv_x_s_i32m1_i32(r);
    }

    return (H_sum == T_sum) ? 0 : 1;
}
