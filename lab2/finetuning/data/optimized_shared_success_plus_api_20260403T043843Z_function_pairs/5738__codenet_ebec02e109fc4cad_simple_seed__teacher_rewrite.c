/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5738
 * Dataset record id: teacher::codenet_ebec02e109fc4cad_simple_seed::grounded_direct_v1
 * sample_id: codenet_ebec02e109fc4cad_simple_seed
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
int solve(const int *x, const int *y, const int *z, int n) {
    if (n <= 0) {
        return 0;
    }
    int min = x[0] + y[0] + z[0];
    for (int i = 1; i < n; ++i) {
        int sum = x[i] + y[i] + z[i];
        if (sum < min) {
            min = sum;
        }
    }
    return min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *x, const int *y, const int *z, int n)
{
    if (n <= 0) {
        return 0;
    }

    int32_t minv = (int32_t)(x[0] + y[0] + z[0]);
    size_t nsize = (size_t)n;

    size_t vlmax = __riscv_vsetvl_e32m8((size_t)-1);
    vint32m8_t vmin = __riscv_vmv_v_x_i32m8(minv, vlmax);

    size_t vec_end = 1;
    if (nsize > 1) {
        size_t remaining = nsize - 1;
        vec_end = (size_t)1 + (remaining / vlmax) * vlmax;
    }

    for (size_t i = 1; i < vec_end; i += vlmax) {
        vint32m8_t vxv = __riscv_vle32_v_i32m8((const int32_t *)(x + i), vlmax);
        vint32m8_t vyv = __riscv_vle32_v_i32m8((const int32_t *)(y + i), vlmax);
        vint32m8_t vzv = __riscv_vle32_v_i32m8((const int32_t *)(z + i), vlmax);

        vint32m8_t vsv = __riscv_vadd_vv_i32m8(vxv, vyv, vlmax);
        vsv = __riscv_vadd_vv_i32m8(vsv, vzv, vlmax);
        vmin = __riscv_vmin_vv_i32m8(vmin, vsv, vlmax);
    }

    for (size_t i = vec_end; i < nsize; ++i) {
        int32_t sum = (int32_t)(x[i] + y[i] + z[i]);
        if (sum < minv) {
            minv = sum;
        }
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(minv, 1);
    vint32m1_t vred = __riscv_vredmin_vs_i32m8_i32m1(vmin, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
