/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1219
 * Dataset record id: teacher::codenet_2b3b452ad9abcd8b_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b3b452ad9abcd8b_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(double *restrict x_io,
                                          long long *restrict int_part,
                                          unsigned char *restrict frac_digits,
                                          int n,
                                          int d)
{
    for (int i = 0; i < n; ++i) {
        double __x = x_io[i];

        long long __t = (long long)__x;
        if ((double)__t > __x) --__t;
        int_part[i] = __t;

        __x -= (double)__t;

        int __j = 0;
        while (__j < d) {
            long double __y = (long double)__x * 10.0L;
            __x *= 10.0;

            long double __y_eps = __y + 1e-9L;
            long long __c_ll = (long long)__y_eps;
            if ((long double)__c_ll > __y_eps) --__c_ll;

            int __c = (int)__c_ll;
            if (__c == 10) __c--;

            frac_digits[(long long)i * (long long)d + (long long)__j] = (unsigned char)__c;

            long long __fy = (long long)__y;
            if ((long double)__fy > __y) --__fy;
            __x -= (double)__fy;

            ++__j;
        }

        x_io[i] = __x;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(double *restrict x_io, long long *restrict int_part, unsigned char *restrict frac_digits, int n, int d)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x_io + i, vl);

        vint64m1_t vt = __riscv_vfcvt_x_f_v_i64m1(vx, vl);
        vfloat64m1_t vt_d = __riscv_vfcvt_f_x_v_f64m1(vt, vl);
        vbool64_t m = __riscv_vmfgt_vv_f64m1_b64(vt_d, vx, vl);
        vint64m1_t vt_m1 = __riscv_vsub_vx_i64m1(vt, 1, vl);
        vt = __riscv_vmerge_vvm_i64m1(vt, vt_m1, m, vl);

        __riscv_vse64_v_i64m1((long *)(int_part + i), vt, vl);

        vt_d = __riscv_vfcvt_f_x_v_f64m1(vt, vl);
        vx = __riscv_vfsub_vv_f64m1(vx, vt_d, vl);
        __riscv_vse64_v_f64m1(x_io + i, vx, vl);

        i += (int)vl;
    }

    for (int ii = 0; ii < n; ++ii) {
        double __x = x_io[ii];

        int __j = 0;
        while (__j < d) {
            long double __y = (long double)__x * 10.0L;
            __x *= 10.0;

            long double __y_eps = __y + 1e-9L;
            long long __c_ll = (long long)__y_eps;
            if ((long double)__c_ll > __y_eps) --__c_ll;

            int __c = (int)__c_ll;
            if (__c == 10) __c--;

            frac_digits[(long long)ii * (long long)d + (long long)__j] = (unsigned char)__c;

            long long __fy = (long long)__y;
            if ((long double)__fy > __y) --__fy;
            __x -= (double)__fy;

            ++__j;
        }

        x_io[ii] = __x;
    }
}
