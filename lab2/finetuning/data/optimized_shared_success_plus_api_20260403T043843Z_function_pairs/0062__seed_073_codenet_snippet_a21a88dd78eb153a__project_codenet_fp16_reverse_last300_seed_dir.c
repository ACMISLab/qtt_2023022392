/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0062
 * Dataset record id: seed_073_codenet_snippet_a21a88dd78eb153a
 * sample_id: seed_073_codenet_snippet_a21a88dd78eb153a
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
void seed_fn_073_codenet_snip(
    int LG,
    int stride,
    int fl,
    const _Float16 *restrict base_re,
    const _Float16 *restrict base_im,
    float *restrict out_re,
    float *restrict out_im)
{
    for (int len = 1; len <= LG; ++len) {
        int half = 1 << (len - 1);
        float wlen_re = (float)base_re[len];
        float wlen_im = (float)base_im[len];
        if (fl < 0) {
            wlen_im = -wlen_im;
        }

        float wr = 1.0f;
        float wi = 0.0f;
        int base = len * stride;
        for (int j = 0; j < half; ++j) {
            out_re[base + j] = wr;
            out_im[base + j] = wi;
            float nr = wr * wlen_re - wi * wlen_im;
            float ni = wr * wlen_im + wi * wlen_re;
            wr = nr;
            wi = ni;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_073_codenet_snip(
    int LG,
    int stride,
    int fl,
    const _Float16 *restrict base_re,
    const _Float16 *restrict base_im,
    float *restrict out_re,
    float *restrict out_im)
{
    for (int len = 1; len <= LG; ++len) {
        int half = 1 << (len - 1);
        float wlen_re = (float)base_re[len];
        float wlen_im = (float)base_im[len];
        if (fl < 0) {
            wlen_im = -wlen_im;
        }

        float wr = 1.0f;
        float wi = 0.0f;
        int base = len * stride;
        int j = 0;
        while (j < half) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(half - j));

            vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);

            vfloat32m1_t pre = __riscv_vfmv_v_f_f32m1(wlen_re, vl);
            vfloat32m1_t pim = __riscv_vfmv_v_f_f32m1(wlen_im, vl);

            for (size_t s = 1; s < vl; s <<= 1) {
                vfloat32m1_t prev_re = __riscv_vslideup_vx_f32m1(vone, pre, s, vl);
                vfloat32m1_t prev_im = __riscv_vslideup_vx_f32m1(vzero, pim, s, vl);

                vfloat32m1_t t0 = __riscv_vfmul_vv_f32m1(pre, prev_re, vl);
                vfloat32m1_t t1 = __riscv_vfmul_vv_f32m1(pim, prev_im, vl);
                vfloat32m1_t new_re = __riscv_vfsub_vv_f32m1(t0, t1, vl);

                vfloat32m1_t t2 = __riscv_vfmul_vv_f32m1(pre, prev_im, vl);
                vfloat32m1_t t3 = __riscv_vfmul_vv_f32m1(pim, prev_re, vl);
                vfloat32m1_t new_im = __riscv_vfadd_vv_f32m1(t2, t3, vl);

                pre = new_re;
                pim = new_im;
            }

            vfloat32m1_t pow_re = __riscv_vslideup_vx_f32m1(vone, pre, 1, vl);
            vfloat32m1_t pow_im = __riscv_vslideup_vx_f32m1(vzero, pim, 1, vl);

            vfloat32m1_t ore = __riscv_vfmul_vf_f32m1(pow_re, wr, vl);
            vfloat32m1_t tmp = __riscv_vfmul_vf_f32m1(pow_im, wi, vl);
            ore = __riscv_vfsub_vv_f32m1(ore, tmp, vl);

            vfloat32m1_t oim = __riscv_vfmul_vf_f32m1(pow_im, wr, vl);
            tmp = __riscv_vfmul_vf_f32m1(pow_re, wi, vl);
            oim = __riscv_vfadd_vv_f32m1(oim, tmp, vl);

            __riscv_vse32_v_f32m1(out_re + base + j, ore, vl);
            __riscv_vse32_v_f32m1(out_im + base + j, oim, vl);

            vfloat32m1_t last_re_v = __riscv_vslidedown_vx_f32m1(pre, vl - 1, vl);
            vfloat32m1_t last_im_v = __riscv_vslidedown_vx_f32m1(pim, vl - 1, vl);
            float last_re = __riscv_vfmv_f_s_f32m1_f32(last_re_v);
            float last_im = __riscv_vfmv_f_s_f32m1_f32(last_im_v);

            float new_wr = wr * last_re - wi * last_im;
            float new_wi = wr * last_im + wi * last_re;
            wr = new_wr;
            wi = new_wi;

            j += (int)vl;
        }
    }
}
