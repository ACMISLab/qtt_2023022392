/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3559
 * Dataset record id: teacher::codenet_887993654fcd7e7a_simple_seed::grounded_direct_v1
 * sample_id: codenet_887993654fcd7e7a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void codenet_simple_seed_fp_v1(const long long *restrict a, double *restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        long long t = a[i];
        long long s = 0;
        for (; t; t /= 10) s += t % 10;
        out[i] = (double)a[i] / (double)s;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const long long *restrict a, double *restrict out, int n)
{
    if (n <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        int64_t denom[vl];
        for (size_t j = 0; j < vl; ++j) {
            long long t = a[i + (int)j];
            long long s = 0;
            for (; t; t /= 10) s += (t % 10);
            denom[j] = (int64_t)s;
        }

        vint64m1_t va = __riscv_vle64_v_i64m1((const int64_t *)a + i, vl);
        vfloat64m1_t vnum = __riscv_vfcvt_f_x_v_f64m1(va, vl);
        vint64m1_t vden_i = __riscv_vle64_v_i64m1(denom, vl);
        vfloat64m1_t vden = __riscv_vfcvt_f_x_v_f64m1(vden_i, vl);
        vfloat64m1_t vres = __riscv_vfdiv_vv_f64m1(vnum, vden, vl);
        __riscv_vse64_v_f64m1(out + i, vres, vl);

        i += (int)vl;
    }
}
