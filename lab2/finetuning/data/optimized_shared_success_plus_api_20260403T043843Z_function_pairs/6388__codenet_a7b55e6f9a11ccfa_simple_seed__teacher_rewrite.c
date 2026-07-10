/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6388
 * Dataset record id: teacher::codenet_a7b55e6f9a11ccfa_simple_seed::skeleton_first_v1
 * sample_id: codenet_a7b55e6f9a11ccfa_simple_seed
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
int mypow(const int *arr, int n){
    int r = 1;
    int i = 0;
    while (i < n) {
        r *= arr[i];
        ++i;
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mypow(const int *arr, int n)
{
    int32_t scalar_prod = 1;
    if (n <= 0) {
        return 1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vprod = __riscv_vmv_v_x_i32m1(1, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vlmax);
        vprod = __riscv_vmul_vv_i32m1(vprod, v, vlmax);
    }

    for (; i < n; ++i) {
        scalar_prod *= (int32_t)arr[i];
    }

    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    int32_t tmp[1];

    size_t vl = vlmax;
    vint32m1_t vred = vprod;
    while (vl > 1) {
        if (vl & 1u) {
            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vred, vl - 1u, vl);
            __riscv_vse32_v_i32m1(tmp, vlast, vl1);
            scalar_prod *= tmp[0];
        }

        size_t half = vl / 2u;
        vint32m1_t vhi = __riscv_vslidedown_vx_i32m1(vred, half, vl);
        vred = __riscv_vmul_vv_i32m1(vred, vhi, half);
        vl = half;
    }

    __riscv_vse32_v_i32m1(tmp, vred, vl1);
    scalar_prod *= tmp[0];

    return (int)scalar_prod;
}
