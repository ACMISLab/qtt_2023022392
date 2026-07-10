/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6276
 * Dataset record id: teacher::codenet_e3ad2484f43ff770_simple_seed::whitelist_strict_v1
 * sample_id: codenet_e3ad2484f43ff770_simple_seed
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
void codenet_simple_seed_fp_v1(const double *restrict x_in,
                               int n,
                               int d,
                               long long *restrict int_part_out,
                               float *restrict frac_digits_out)
{
    extern double floor(double);

    if (n <= 0 || d <= 0) return;

    int i = 0;
    while (i < n) {
        double x = x_in[i];
        long long t = (long long)floor(x);
        int_part_out[i] = t;
        i++;
    }

    double scale = 10.0;
    int k = 0;
    while (k < d) {
        i = 0;
        while (i < n) {
            double frac = x_in[i] - (double)int_part_out[i];
            double y = frac * scale;
            long long c = (long long)floor(y);
            long long digit = c - (c / 10LL) * 10LL;
            frac_digits_out[k * (long long)n + i] = (float)digit;
            i++;
        }
        scale *= 10.0;
        k++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const double *restrict x_in, int n, int d, long long *restrict int_part_out, float *restrict frac_digits_out)
{
    if (n <= 0 || d <= 0) return;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));
        vfloat64m2_t vx = __riscv_vle64_v_f64m2(x_in + i, vl);

        vint64m2_t vit = __riscv_vfcvt_rtz_x_f_v_i64m2(vx, vl);
        vfloat64m2_t vxt = __riscv_vfcvt_f_x_v_f64m2(vit, vl);

        vbool32_t mneg = __riscv_vmflt_vf_f64m2_b32(vx, 0.0, vl);
        vbool32_t mint = __riscv_vmfeq_vv_f64m2_b32(vx, vxt, vl);
        vbool32_t madj = __riscv_vmand_mm_b32(mneg, __riscv_vmnot_m_b32(mint, vl), vl);
        vit = __riscv_vsub_vx_i64m2_m(madj, vit, 1, vl);

        __riscv_vse64_v_i64m2((int64_t *)int_part_out + i, vit, vl);
        i += (int)vl;
    }

    double scale = 10.0;
    int k = 0;
    while (k < d) {
        i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));

            vfloat64m2_t vx = __riscv_vle64_v_f64m2(x_in + i, vl);
            vint64m2_t vintp = __riscv_vle64_v_i64m2((const int64_t *)int_part_out + i, vl);
            vfloat64m2_t vintpf = __riscv_vfcvt_f_x_v_f64m2(vintp, vl);

            vfloat64m2_t vfrac = __riscv_vfsub_vv_f64m2(vx, vintpf, vl);
            vfloat64m2_t vy = __riscv_vfmul_vf_f64m2(vfrac, scale, vl);

            vint64m2_t vyi = __riscv_vfcvt_rtz_x_f_v_i64m2(vy, vl);
            vfloat64m2_t vy10 = __riscv_vfmul_vf_f64m2(vy, 0.1, vl);
            vint64m2_t vq = __riscv_vfcvt_rtz_x_f_v_i64m2(vy10, vl);

            vint64m2_t vq10 = __riscv_vmul_vx_i64m2(vq, 10, vl);
            vint64m2_t vdig = __riscv_vsub_vv_i64m2(vyi, vq10, vl);
            vfloat64m2_t vdig_f64 = __riscv_vfcvt_f_x_v_f64m2(vdig, vl);

            size_t vl32 = __riscv_vsetvl_e32m1(vl);
            vfloat32m1_t vdig_f32 = __riscv_vfncvt_f_f_w_f32m1(vdig_f64, vl32);
            __riscv_vse32_v_f32m1(frac_digits_out + (long long)k * (long long)n + i, vdig_f32, vl32);

            i += (int)vl32;
        }
        scale *= 10.0;
        k++;
    }
}
