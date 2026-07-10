/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0047
 * Dataset record id: seed_056_codenet_snippet_5ff5041dd73c6977
 * sample_id: seed_056_codenet_snippet_5ff5041dd73c6977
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
int seed_fn_056_codenet_snip(int n, int t_sum, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict smax, int smax_len) {
    int ct = 1;
    if (n > 0 && smax_len > 0) {
        smax[0] = (float)v[0];
    }
    if (n > 0 && t_sum >= 0 && t_sum < smax_len) {
        smax[t_sum] = (float)v[n - 1];
    }
    for (int i = 0; i < n; i++) {
        int tt = (int)((float)t[i]);
        while (tt > 0 && (ct - 1) >= 0 && (ct - 1) < smax_len) {
            float vi = (float)v[i];
            smax[ct - 1] = vi;
            ct++;
            tt--;
        }
    }
    return ct;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_056_codenet_snip(int n, int t_sum, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict smax, int smax_len) {
    int ct = 1;
    if (n > 0 && smax_len > 0) {
        smax[0] = (float)v[0];
    }
    if (n > 0 && t_sum >= 0 && t_sum < smax_len) {
        smax[t_sum] = (float)v[n - 1];
    }
    for (int i = 0; i < n; i++) {
        int tt = (int)((float)t[i]);
        int pos = ct - 1;
        if (tt > 0 && pos >= 0 && pos < smax_len) {
            int remaining = smax_len - pos;
            int count = tt < remaining ? tt : remaining;
            float vi = (float)v[i];
            while (count > 0) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)count);
                vfloat32m8_t vfill = __riscv_vfmv_v_f_f32m8(vi, vl);
                __riscv_vse32_v_f32m8(smax + pos, vfill, vl);
                pos += (int)vl;
                count -= (int)vl;
            }
            ct = pos + 1;
        }
    }
    return ct;
}
