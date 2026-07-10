/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0045
 * Dataset record id: seed_054_codenet_snippet_6c4ef7affae57ee9
 * sample_id: seed_054_codenet_snippet_6c4ef7affae57ee9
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
float seed_fn_054_codenet_snip(int n, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict z, int z_len) {
    int to = 0;
    int id = 0;
    for (int k = 0; k < z_len; k++) {
        z[k] = 0.0f;
    }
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
            float p1 = z[id - 1] + 1.0f;
            z[id] = p1 < vi ? p1 : vi;
        }
        id--;
        if (id < 0) {
            id = 0;
        }
    }
    float mv = 0.0f;
    for (int i = 0; i < z_len; i++) {
        float zi = z[i];
        if (zi > mv) {
            mv = zi;
        }
    }
    return mv;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_054_codenet_snip(int n, const _Float16 *restrict t, const _Float16 *restrict v, float *restrict z, int z_len) {
    int to = 0;
    int id = 0;
    for (int k = 0; k < z_len;) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(z_len - k));
        vfloat32m2_t vz = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        __riscv_vse32_v_f32m2(z + k, vz, vl);
        k += (int)vl;
    }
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

    size_t vlmax = __riscv_vsetvl_e32m2((size_t)-1);
    vfloat32m2_t vmax = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
    for (int k = 0; k < z_len; k += (int)vlmax) {
        int rem = z_len - k;
        vuint32m2_t vid = __riscv_vid_v_u32m2(vlmax);
        vbool16_t m = __riscv_vmsltu_vx_u32m2_b16(vid, (unsigned)rem, vlmax);
        vfloat32m2_t vz = __riscv_vle32_v_f32m2_m(m, z + k, vlmax);
        vmax = __riscv_vfmax_vv_f32m2_m(m, vmax, vz, vlmax);
    }
    vfloat32m1_t red = __riscv_vfredmax_vs_f32m2_f32m1(vmax, __riscv_vfmv_v_f_f32m1(0.0f, 1), vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(red);
}
