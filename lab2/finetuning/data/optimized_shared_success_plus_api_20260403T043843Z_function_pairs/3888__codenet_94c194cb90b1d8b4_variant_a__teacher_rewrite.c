/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3888
 * Dataset record id: teacher::codenet_94c194cb90b1d8b4_variant_a::grounded_direct_v1
 * sample_id: codenet_94c194cb90b1d8b4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_retry_fission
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
double fast_power_reduce_array(const double *a, const int *b, int n)
{
    int i = 0;
    double total = 0.0;
    while (i < n) {
        double base = a[i];
        int exp = b[i];
        unsigned int e;
        double result = 1.0;
        int negative = 0;

        if (exp < 0) {
            negative = 1;
            e = (unsigned int)(-(exp + 1)) + 1U;
        } else {
            e = (unsigned int)exp;
        }

        while (e) {
            if (e & 1U) {
                result = result * base;
            }
            base = base * base;
            e = e >> 1;
        }

        if (negative) {
            result = 1.0 / result;
        }

        total += result;
        i++;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double fast_power_reduce_array(const double *a, const int *b, int n)
{
    if (n <= 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    double acc_buf[vlmax];
    vfloat64m2_t vzero = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
    __riscv_vse64_v_f64m2(acc_buf, vzero, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));

        vfloat64m2_t vbase = __riscv_vle64_v_f64m2((const double *)(a + i), vl);
        vint32m1_t vexp = __riscv_vle32_v_i32m1((const int32_t *)(b + i), vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vexp, 0, vl);
        vint32m1_t vtmp = __riscv_vadd_vx_i32m1(vexp, 1, vl);
        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(vzero_i, vtmp, vl);
        vabs = __riscv_vadd_vx_i32m1(vabs, 1, vl);

        vint32m1_t vexp_abs = __riscv_vmerge_vvm_i32m1(vexp, vabs, m_neg, vl);
        vuint32m1_t ve = __riscv_vreinterpret_v_i32m1_u32m1(vexp_abs);

        vfloat64m2_t vresult = __riscv_vfmv_v_f_f64m2(1.0, vl);
        for (int bit = 0; bit < 32; ++bit) {
            vuint32m1_t vlsb = __riscv_vand_vx_u32m1(ve, 1U, vl);
            vint32m1_t vlsb_i = __riscv_vreinterpret_v_u32m1_i32m1(vlsb);
            vbool32_t m_lsb = __riscv_vmsne_vx_i32m1_b32(vlsb_i, 0, vl);

            vresult = __riscv_vfmul_vv_f64m2_m(m_lsb, vresult, vbase, vl);
            vbase = __riscv_vfmul_vv_f64m2(vbase, vbase, vl);
            ve = __riscv_vsrl_vx_u32m1(ve, 1, vl);
        }

        vfloat64m2_t vone = __riscv_vfmv_v_f_f64m2(1.0, vl);
        vfloat64m2_t vrecip = __riscv_vfdiv_vv_f64m2(vone, vresult, vl);
        vresult = __riscv_vmerge_vvm_f64m2(vresult, vrecip, m_neg, vl);

        vfloat64m2_t vacc = __riscv_vle64_v_f64m2((const double *)acc_buf, vl);
        vacc = __riscv_vfadd_vv_f64m2(vacc, vresult, vl);
        __riscv_vse64_v_f64m2(acc_buf, vacc, vl);

        i += (int)vl;
    }

    vfloat64m2_t vacc_full = __riscv_vle64_v_f64m2((const double *)acc_buf, vlmax);
    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vtotal = __riscv_vfredusum_vs_f64m2_f64m1(vacc_full, vzero1, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vtotal);
}
