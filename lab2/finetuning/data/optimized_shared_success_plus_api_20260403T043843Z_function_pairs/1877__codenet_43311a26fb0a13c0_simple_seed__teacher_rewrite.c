/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1877
 * Dataset record id: teacher::codenet_43311a26fb0a13c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_43311a26fb0a13c0_simple_seed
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
int sum(const int *A, int B, int l, int r){
    int res = 0;
    while (l < r) {
        if (l % B) {
            res += A[l];
            ++l;
        } else if (r % B) {
            --r;
            res += A[r];
        } else {
            res += A[l];
            ++l;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum(const int *A, int B, int l, int r)
{
    (void)B;
    if (l >= r) {
        return 0;
    }

    const int32_t *p = (const int32_t *)(A + l);
    size_t n = (size_t)(r - l);

    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= n; i += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    if (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t out = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&out, red, vl1);
    return (int)out;
}
