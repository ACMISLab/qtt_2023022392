/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3763
 * Dataset record id: teacher::codenet_90b01d11d0631b2a_simple_seed::grounded_direct_v1
 * sample_id: codenet_90b01d11d0631b2a_simple_seed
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
int split_sum(const int *restrict s, int n, int i) {
    int temp = 0;
    for (int j = 0; j <= i; ++j) {
        temp += s[j];
    }
    for (int j = n - 1; j > i; --j) {
        temp += s[j];
    }
    return temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int split_sum(const int *restrict s, int n, int i)
{
    (void)i;

    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(s + idx), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        idx += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t temp = 0;
    __riscv_vse32_v_i32m1(&temp, vsum, (size_t)1);
    return (int)temp;
}
