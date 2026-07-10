/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6077
 * Dataset record id: teacher::codenet_5b1beba95e95b72a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_5b1beba95e95b72a_simple_seed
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
void simple_seed(int a, int l, int *restrict b) {
    int now = 0;
    int nowl = 0;

    for (int i = 0; i < 7; ++i) {
        b[i] = 0;
    }

    while (a > 0 && nowl < l) {
        b[now] = a % 10;
        a /= 10;
        ++now;
        ++nowl;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int a, int l, int *restrict b)
{
    int *p = b;
    size_t rem = 7;
    while (rem) {
        size_t vl = __riscv_vsetvl_e32m1(rem);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)p, vz, vl);
        p += vl;
        rem -= vl;
    }

    int nowl = 0;
    int *dst = b;
    while (a > 0 && nowl < l) {
        *dst++ = a % 10;
        a /= 10;
        ++nowl;
    }
}
