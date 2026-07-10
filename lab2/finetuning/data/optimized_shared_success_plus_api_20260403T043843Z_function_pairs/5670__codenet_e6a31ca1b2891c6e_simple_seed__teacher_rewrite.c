/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5670
 * Dataset record id: teacher::codenet_e6a31ca1b2891c6e_simple_seed::grounded_direct_v1
 * sample_id: codenet_e6a31ca1b2891c6e_simple_seed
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
int get(const int *restrict t, int n) {
    int a = 0;
    int b = 1;
    for (int i = n - 1; i >= 0; --i) {
        a += b * t[i];
        b *= 10;
    }
    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int get(const int *restrict t, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    long long b = 1;
    int idx = n - 1;
    while (idx >= 0) {
        size_t remaining = (size_t)idx + 1;
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        const int32_t *base = (const int32_t *)t + idx;
        vint32m1_t vt = __riscv_vlse32_v_i32m1(base, -(ptrdiff_t)sizeof(int32_t), vl);

        int32_t w_arr[vl];
        long long wb = b;
        for (size_t k = 0; k < vl; ++k) {
            w_arr[k] = (int32_t)wb;
            wb *= 10;
        }
        b = wb;

        vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)w_arr, vl);
        vacc = __riscv_vwmacc_vv_i64m2(vacc, vt, vw, vl);

        idx -= (int)vl;
    }

    size_t vlr = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, zero, vlr);

    int64_t out = 0;
    __riscv_vse64_v_i64m1(&out, red, 1);
    return (int)out;
}
