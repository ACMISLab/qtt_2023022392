/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0878
 * Dataset record id: teacher::codenet_172d471a9639cdca_simple_seed::grounded_direct_v1
 * sample_id: codenet_172d471a9639cdca_simple_seed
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
int int_pow(const int *arr, int idx, int m) {
    int ans = 1;
    int n = *(arr + idx);
    while (m > 0) {
        ans *= n;
        m--;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int int_pow(const int *arr, int idx, int m)
{
    int n = *(arr + idx);
    if (m <= 0) {
        return 1;
    }

    int ans = 1;
    int base = n;

    size_t vl = __riscv_vsetvl_e32m1((size_t)2);
    while (m > 0) {
        int32_t vals[2];
        vals[0] = (int32_t)ans;
        vals[1] = (int32_t)base;

        vint32m1_t vvals = __riscv_vle32_v_i32m1(vals, vl);
        vint32m1_t vbase = __riscv_vmv_v_x_i32m1((int32_t)base, vl);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vvals, vbase, vl);

        __riscv_vse32_v_i32m1(vals, vprod, vl);

        if (m & 1) {
            ans = (int)vals[0];
        }
        base = (int)vals[1];
        m >>= 1;
    }

    return ans;
}
