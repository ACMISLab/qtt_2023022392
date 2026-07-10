/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0044
 * Dataset record id: seed_053_codenet_snippet_d2bb2c69f71bdb7e
 * sample_id: seed_053_codenet_snippet_d2bb2c69f71bdb7e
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
int seed_fn_053_codenet_snip(int n, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict z, int z_len) {
    int to = 0;
    int id = 0;
    for (int i = 0; i < n; i++) {
        to += (int)((float)t[i]);
        if (id >= 0 && id < z_len) {
            float vi = (float)v[i];
            if (vi < z[id]) {
                z[id] = vi;
            }
        }
        for (id++; id <= to && id < z_len; id++) {
            float vi = (float)v[i];
            float prev = z[id - 1] + 1.0f;
            z[id] = prev < vi ? prev : vi;
        }
        id--;
        if (id < 0) {
            id = 0;
        }
    }
    return id;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_053_codenet_snip(int n, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict z, int z_len) {
    int to = 0;
    int id = 0;
    for (int i = 0; i < n; i++) {
        to += (int)((float)t[i]);
        if (id >= 0 && id < z_len) {
            float vi = (float)v[i];
            if (vi < z[id]) {
                z[id] = vi;
            }
        }
        int start = id + 1;
        int end = to;
        if (end >= z_len) {
            end = z_len - 1;
        }
        if (start <= end) {
            float vi = (float)v[i];
            float base = z[id];
            for (int k = start; k <= end;) {
                size_t vl = __riscv_vsetvl_e32m2((size_t)(end - k + 1));
                vuint32m2_t vid = __riscv_vid_v_u32m2(vl);
                vfloat32m2_t fidx = __riscv_vfcvt_f_xu_v_f32m2(vid, vl);
                fidx = __riscv_vfadd_vf_f32m2(fidx, (float)(k - id), vl);
                vfloat32m2_t ramp = __riscv_vfadd_vf_f32m2(fidx, base, vl);
                vfloat32m2_t vvi = __riscv_vfmv_v_f_f32m2(vi, vl);
                vfloat32m2_t out = __riscv_vfmin_vv_f32m2(ramp, vvi, vl);
                __riscv_vse32_v_f32m2(z + k, out, vl);
                k += (int)vl;
            }
            id = end;
        }
    }
    return id;
}
