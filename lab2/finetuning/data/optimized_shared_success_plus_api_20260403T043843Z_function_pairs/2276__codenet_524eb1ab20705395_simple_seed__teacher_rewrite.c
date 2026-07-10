/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2276
 * Dataset record id: teacher::codenet_524eb1ab20705395_simple_seed::grounded_direct_v1
 * sample_id: codenet_524eb1ab20705395_simple_seed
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
int product_desc(const int *arr, int n){
    int sum=1;
    for(int i=n;i>=1;i--)sum*=arr[i-1];
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int product_desc(const int *arr, int n)
{
    if (n <= 0) return 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vprod = __riscv_vmv_v_x_i32m1(1, vlmax);

    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + idx), vl);
        vprod = __riscv_vmul_vv_i32m1(vprod, va, vl);
        idx += (int)vl;
    }

    size_t vl = vlmax;
    vint32m1_t v = vprod;
    int prod = 1;
    while (vl > 1) {
        if (vl & 1) {
            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(v, vl - 1, vl);
            prod *= (int)__riscv_vmv_x_s_i32m1_i32(vlast);
            vl -= 1;
            if (vl == 1) break;
        }

        size_t half = vl >> 1;
        vint32m1_t vshift = __riscv_vslidedown_vx_i32m1(v, half, vl);
        v = __riscv_vmul_vv_i32m1(v, vshift, half);
        vl = half;
    }

    prod *= (int)__riscv_vmv_x_s_i32m1_i32(v);
    return prod;
}
