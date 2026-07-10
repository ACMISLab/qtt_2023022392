/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0244
 * Dataset record id: seed_263_codenet_snippet_541baf3ada7f1603
 * sample_id: seed_263_codenet_snippet_541baf3ada7f1603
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
double seed_fn_263_codenet_snip(const _Float16 *restrict p, int start, int k) {
    double ans = 0.0;
    for (int i = 0; i < k; i++) {
        int idx = start + i;
        float pv = (float)p[idx];
        int limit = (int)pv;
        double sum = 0.0;
        for (int j = 1; j <= limit; j++) {
            sum += (double)j;
        }
        if (limit > 0) {
            ans += sum / (double)limit;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_263_codenet_snip(const _Float16 *restrict p, int start, int k) {
    if (k <= 0) {
        return 0.0;
    }

    const _Float16 *base = p + (size_t)start;
    size_t n = (size_t)k;
    size_t i = 0;

    size_t vlmax = __riscv_vsetvl_e16m1(n);
    vfloat64m4_t vacc = __riscv_vfmv_v_f_f64m4(0.0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1(n - i);
        vfloat16m1_t vp16 = __riscv_vle16_v_f16m1(base + i, vl);
        vfloat32m2_t vp32 = __riscv_vfwcvt_f_f_v_f32m2(vp16, vl);
        vint32m2_t vlim = __riscv_vfcvt_rtz_x_f_v_i32m2(vp32, vl);

        vbool16_t mpos = __riscv_vmsgt_vx_i32m2_b16(vlim, 0, vl);
        vint32m2_t vlim1 = __riscv_vadd_vx_i32m2(vlim, 1, vl);
        vfloat32m2_t vlim1f = __riscv_vfcvt_f_x_v_f32m2(vlim1, vl);
        vfloat32m2_t vterm32 = __riscv_vfmul_vf_f32m2(vlim1f, 0.5f, vl);
        vfloat64m4_t vterm64 = __riscv_vfwcvt_f_f_v_f64m4(vterm32, vl);

        vacc = __riscv_vfadd_vv_f64m4_m(mpos, vacc, vterm64, vl);
        i += vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m4_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vsum);
}
