/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5332
 * Dataset record id: teacher::codenet_d3ed537a9c035916_simple_seed::grounded_direct_v1
 * sample_id: codenet_d3ed537a9c035916_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void simple_seed(double n, const float *in, float *out, int len) {
    double nn = n < 0.0 ? -n : n;
    double best = 0.0, pow10 = 1.0;
    int dig = 0;
    while (pow10 <= nn * 100.0 && dig < 10) {
        long long p10 = (long long)pow10, block = p10 * 10LL;
        long long ni = (long long)nn, base = ni - (block ? (ni % block) : 0LL);
        long long v = base + (long long)(dig + 1) * p10 - 1LL;
        if ((double)v >= nn) {
            double s = (double)v / (double)(v + 1LL);
            best = s > best ? s : best;
        }
        pow10 *= 10.0;
        dig++;
    }
    float scale = (float)(1.0 + best);
    int i = 0;
    while (i < len) {
        float x = in[i];
        out[i] = x * scale + (float)(best * (double)i * 1e-7);
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(double n, const float *in, float *out, int len)
{
    double nn = n < 0.0 ? -n : n;
    double best = 0.0, pow10 = 1.0;
    int dig = 0;
    while (pow10 <= nn * 100.0 && dig < 10) {
        long long p10 = (long long)pow10, block = p10 * 10LL;
        long long ni = (long long)nn, base = ni - (block ? (ni % block) : 0LL);
        long long v = base + (long long)(dig + 1) * p10 - 1LL;
        if ((double)v >= nn) {
            double s = (double)v / (double)(v + 1LL);
            best = s > best ? s : best;
        }
        pow10 *= 10.0;
        dig++;
    }

    float scale = (float)(1.0 + best);

    const double corr_scale = best * 1e-7;

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(len - i));

        vfloat32m4_t vx = __riscv_vle32_v_f32m4(in + i, vl);
        vfloat32m4_t vprod = __riscv_vfmul_vf_f32m4(vx, scale, vl);

        vuint32m4_t vidx = __riscv_vid_v_u32m4(vl);
        vidx = __riscv_vadd_vx_u32m4(vidx, (unsigned int)i, vl);
        vfloat64m8_t vidx_f = __riscv_vfwcvt_f_xu_v_f64m8(vidx, vl);
        vfloat64m8_t vcorr_d = __riscv_vfmul_vf_f64m8(vidx_f, corr_scale, vl);
        vfloat32m4_t vcorr = __riscv_vfncvt_f_f_w_f32m4(vcorr_d, vl);

        vfloat32m4_t vout = __riscv_vfadd_vv_f32m4(vprod, vcorr, vl);
        __riscv_vse32_v_f32m4(out + i, vout, vl);
        i += (int)vl;
    }
}
