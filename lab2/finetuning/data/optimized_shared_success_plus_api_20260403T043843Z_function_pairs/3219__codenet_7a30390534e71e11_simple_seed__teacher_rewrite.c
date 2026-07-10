/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3219
 * Dataset record id: teacher::codenet_7a30390534e71e11_simple_seed::grounded_direct_v1
 * sample_id: codenet_7a30390534e71e11_simple_seed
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
int cmin(int n, const int *restrict s) {
    int min;
    for (int i = 0; i < n; ++i) {
        int v = s[i];
        min = (i == 0 || min > v) ? v : min;
    }
    return min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cmin(int n, const int *restrict s)
{
    int min;
    if (n <= 0) {
        return min;
    }

    size_t i = 0;
    size_t n_left = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m1(n_left);

    vint32m1_t vminv = __riscv_vmv_v_x_i32m1((int32_t)2147483647, vl);
    for (; i + vl <= n_left; i += vl) {
        vint32m1_t v =
            __riscv_vle32_v_i32m1((const int32_t *)((const char *)s + i * sizeof(int)), vl);
        vminv = __riscv_vmin_vv_i32m1(vminv, v, vl);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)2147483647, vl);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vminv, vinit, vl);
    int32_t minv = __riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < n_left; ++i) {
        int32_t v = (int32_t)s[i];
        minv = (v < minv) ? v : minv;
    }
    min = (int)minv;
    return min;
}
