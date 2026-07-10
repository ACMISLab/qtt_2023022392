/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7175
 * Dataset record id: teacher::codenet_3ba2c44a2bfcd493_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3ba2c44a2bfcd493_simple_seed
 * split: val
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
void codenet_simple_seed_fp_v1_simple_seed(const long long *restrict a, double *restrict out_lr, int n) {
    for (int i = 0; i < n; ++i) {
        out_lr[i] = 0.0;
        out_lr[n + i] = 2147483647.0;
    }

    for (int it = 0; it < 1000; ++it) {
        for (int i = 0; i < n; ++i) {
            long double left = (long double)out_lr[i];
            long double right = (long double)out_lr[n + i];
            long double med = (left + right) / 2.0L;
            long double cal = med * med;
            long double thr = (long double)a[i];
            int take_left = (cal < thr);

            long double new_left = take_left ? med : left;
            long double new_right = take_left ? right : med;

            out_lr[i] = (double)new_left;
            out_lr[n + i] = (double)new_right;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const long long *restrict a, double *restrict out_lr, int n)
{
    if (n <= 0) return;

    const double init_right = 2147483647.0;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vright = __riscv_vfmv_v_f_f64m1(init_right, vl);
        __riscv_vse64_v_f64m1(out_lr + i, vzero, vl);
        __riscv_vse64_v_f64m1(out_lr + n + i, vright, vl);
        i += (int)vl;
    }

    for (int it = 0; it < 1000; ++it) {
        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

            double *leftp = out_lr + i;
            double *rightp = out_lr + n + i;

            vfloat64m1_t vleft = __riscv_vle64_v_f64m1(leftp, vl);
            vfloat64m1_t vright = __riscv_vle64_v_f64m1(rightp, vl);

            vfloat64m1_t vmed = __riscv_vfmul_vf_f64m1(__riscv_vfadd_vv_f64m1(vleft, vright, vl), 0.5, vl);
            vfloat64m1_t vcal = __riscv_vfmul_vv_f64m1(vmed, vmed, vl);

            vint64m1_t va = __riscv_vle64_v_i64m1((const int64_t *)(a + i), vl);
            vfloat64m1_t vthr = __riscv_vfcvt_f_x_v_f64m1(va, vl);

            vbool64_t take_left = __riscv_vmflt_vv_f64m1_b64(vcal, vthr, vl);
            vbool64_t take_right = __riscv_vmfge_vv_f64m1_b64(vcal, vthr, vl);

            __riscv_vse64_v_f64m1_m(take_left, leftp, vmed, vl);
            __riscv_vse64_v_f64m1_m(take_right, rightp, vmed, vl);

            i += (int)vl;
        }
    }
}
