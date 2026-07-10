/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0046
 * Dataset record id: seed_055_codenet_snippet_664a3bd40e24eec8
 * sample_id: seed_055_codenet_snippet_664a3bd40e24eec8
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
int seed_fn_055_codenet_snip(int n, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict smax, int smax_len) {
    int ct = 0;
    for (int i = 0; i < n; i++) {
        int tt = (int)((float)t[i]);
        while (tt > 0 && ct < smax_len) {
            float vi = (float)v[i];
            smax[ct] = vi;
            ct++;
            tt--;
        }
    }
    return ct;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_055_codenet_snip(int n, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict smax, int smax_len) {
    int ct = 0;
    for (int i = 0; i < n; i++) {
        int tt = (int)((float)t[i]);
        float vi = (float)v[i];
        while (tt > 0 && ct < smax_len) {
            int rem = smax_len - ct;
            int chunk = tt < rem ? tt : rem;
            size_t vl = __riscv_vsetvl_e32m2((size_t)chunk);
            vfloat32m2_t vvi = __riscv_vfmv_v_f_f32m2(vi, vl);
            __riscv_vse32_v_f32m2(smax + ct, vvi, vl);
            ct += (int)vl;
            tt -= (int)vl;
        }
    }
    return ct;
}
