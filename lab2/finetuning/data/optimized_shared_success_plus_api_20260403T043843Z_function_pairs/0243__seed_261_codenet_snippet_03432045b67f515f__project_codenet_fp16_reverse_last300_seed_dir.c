/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0243
 * Dataset record id: seed_261_codenet_snippet_03432045b67f515f
 * sample_id: seed_261_codenet_snippet_03432045b67f515f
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
double seed_fn_261_codenet_snip(const _Float16 *restrict a, int k) {
    double ans = 0.0;
    double wsum = 0.0;
    for (int i = 0; i < k; ++i) {
        float x = (float)a[i];
        double w = (double)(i + 1);
        ans += w * (double)x;
        wsum += w;
    }
    return wsum > 0.0 ? ans / wsum : 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_261_codenet_snip(const _Float16 *restrict a, int k) {
    if (k <= 0) {
        return 0.0;
    }

    const size_t n = (size_t)k;
    const double wsum = ((double)k * (double)(k + 1)) * 0.5;

    size_t vlmax = __riscv_vsetvl_e32m1(n);
    __riscv_vsetvl_e64m2(vlmax);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);

        __riscv_vsetvl_e16mf2(vl);
        vfloat16mf2_t va16 = __riscv_vle16_v_f16mf2(a + i, vl);
        vfloat32m1_t vx = __riscv_vfwcvt_f_f_v_f32m1(va16, vl);

        __riscv_vsetvl_e32m1(vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
        vfloat32m1_t vw = __riscv_vfcvt_f_xu_v_f32m1(vind, vl);

        vacc = __riscv_vfwmacc_vv_f64m2(vacc, vw, vx, vl);
        i += vl;
    }

    __riscv_vsetvl_e64m1(1);
    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, 1);
    __riscv_vsetvl_e64m2(vlmax);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vinit, vlmax);
    double ans = __riscv_vfmv_f_s_f64m1_f64(vres);
    return ans / wsum;
}
