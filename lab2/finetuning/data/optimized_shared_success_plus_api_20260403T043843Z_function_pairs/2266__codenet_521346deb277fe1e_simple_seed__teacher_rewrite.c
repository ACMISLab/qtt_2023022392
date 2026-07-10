/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2266
 * Dataset record id: teacher::codenet_521346deb277fe1e_simple_seed::grounded_direct_v1
 * sample_id: codenet_521346deb277fe1e_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict x, const double *restrict y, int data_num, int p) {
    double pow(double, double);
    double sqrt(double);

    double total = 0.0;
    if (data_num <= 0) {
        return pow(total, 1.0 / (double)p);
    }
    if (p <= 0) {
        total = (double)data_num;
        return pow(total, 1.0 / (double)p);
    }

    for (int i = 0; i < data_num; ++i) {
        double dis = sqrt(x[i] * x[i] + y[i] * y[i]);
        total += pow(dis, (double)p);
    }
    return pow(total, 1.0 / (double)p);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict x, const double *restrict y, int data_num, int p)
{
    double pow(double, double);
    double sqrt(double);

    double total = 0.0;
    if (data_num <= 0) {
        return pow(total, 1.0 / (double)p);
    }
    if (p <= 0) {
        total = (double)data_num;
        return pow(total, 1.0 / (double)p);
    }

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)data_num);
    const vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    const int is_even = (p & 1) == 0;
    const unsigned int exp_even = (unsigned int)p >> 1;
    const unsigned int exp_odd = (unsigned int)(p - 1) >> 1;

    for (int i = 0; i < data_num; i += (int)vlmax) {
        const size_t rem = (size_t)(data_num - i);
        const vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)rem, vlmax);

        vfloat64m1_t vx = __riscv_vle64_v_f64m1_m(m, x + i, vlmax);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1_m(m, y + i, vlmax);

        vfloat64m1_t r2 = __riscv_vfmul_vv_f64m1(vx, vx, vlmax);
        r2 = __riscv_vfmacc_vv_f64m1(r2, vy, vy, vlmax);

        vfloat64m1_t vpow;
        if (p == 1) {
            vpow = __riscv_vfsqrt_v_f64m1(r2, vlmax);
        } else if (p == 2) {
            vpow = r2;
        } else if (is_even) {
            vfloat64m1_t vres = __riscv_vfmv_v_f_f64m1(1.0, vlmax);
            vfloat64m1_t vbase = r2;
            unsigned int e = exp_even;
            while (e != 0u) {
                if (e & 1u) {
                    vres = __riscv_vfmul_vv_f64m1(vres, vbase, vlmax);
                }
                e >>= 1;
                if (e != 0u) {
                    vbase = __riscv_vfmul_vv_f64m1(vbase, vbase, vlmax);
                }
            }
            vpow = vres;
        } else {
            vfloat64m1_t vres = __riscv_vfmv_v_f_f64m1(1.0, vlmax);
            vfloat64m1_t vbase = r2;
            unsigned int e = exp_odd;
            while (e != 0u) {
                if (e & 1u) {
                    vres = __riscv_vfmul_vv_f64m1(vres, vbase, vlmax);
                }
                e >>= 1;
                if (e != 0u) {
                    vbase = __riscv_vfmul_vv_f64m1(vbase, vbase, vlmax);
                }
            }
            vpow = __riscv_vfmul_vv_f64m1(vres, __riscv_vfsqrt_v_f64m1(r2, vlmax), vlmax);
        }

        vacc = __riscv_vfadd_vv_f64m1_m(m, vacc, vpow, vlmax);
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    total = __riscv_vfmv_f_s_f64m1_f64(vred);

    return pow(total, 1.0 / (double)p);
}
