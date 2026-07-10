/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1569
 * Dataset record id: teacher::codenet_37e20a585aba98ca_simple_seed::grounded_direct_v1
 * sample_id: codenet_37e20a585aba98ca_simple_seed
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
int min(int n, const int *restrict b) {
    int k = 100000000;
    for (int j = 0; j < n; ++j) {
        k = (b[j] < k) ? b[j] : k;
    }
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min(int n, const int *restrict b)
{
    int k = 100000000;
    if (n <= 0) {
        return k;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(k, vlmax);

    int j = 0;
    while (j < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + j), vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vb, vl);
        j += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(k, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
