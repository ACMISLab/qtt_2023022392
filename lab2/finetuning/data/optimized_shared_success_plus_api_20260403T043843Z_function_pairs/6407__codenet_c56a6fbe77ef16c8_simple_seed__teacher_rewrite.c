/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6407
 * Dataset record id: teacher::codenet_c56a6fbe77ef16c8_simple_seed::skeleton_first_v1
 * sample_id: codenet_c56a6fbe77ef16c8_simple_seed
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
int digit_histogram_count(int a, int *restrict s) {
    int p, i;
    int res = 0;

    while (a) {
        ++s[a % 10];
        a /= 10;
    }

    p = 9;
    for (i = 0; i <= p; ++i) {
        res += s[i];
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_histogram_count(int a, int *restrict s)
{
    int p, i;
    int res = 0;

    while (a) {
        ++s[a % 10];
        a /= 10;
    }

    p = 9;
    (void)p;
    (void)i;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    while (idx < 10) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(const void *)(s + idx), vl);
        acc = __riscv_vadd_vv_i32m1(acc, v, vl);
        idx += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(acc, z, vlmax);
    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, red, (size_t)1);
    res = (int)tmp[0];
    return res;
}
