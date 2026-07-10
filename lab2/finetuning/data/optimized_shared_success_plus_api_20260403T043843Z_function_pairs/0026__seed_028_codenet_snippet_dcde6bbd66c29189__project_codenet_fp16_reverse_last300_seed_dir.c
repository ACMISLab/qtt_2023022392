/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0026
 * Dataset record id: seed_028_codenet_snippet_dcde6bbd66c29189
 * sample_id: seed_028_codenet_snippet_dcde6bbd66c29189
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
float seed_fn_028_codenet_snip(const _Float16 *restrict v, int n, int x, const float *restrict c, int c_stride, float *restrict f) {
    if (n <= 0 || x <= 0 || x > n || c_stride <= 0) {
        return 0.0f;
    }
    int idx = n - x;
    float s = (float)v[idx];
    int a = 0;
    int b = 0;
    float ans = s;
    for (int i = 0; i < n; i++) {
        float m = (float)v[i];
        if (m > ans) {
            ans = m;
        }
        if (m == s) {
            a++;
            if (i >= n - x) {
                b++;
            }
        }
    }
    float val = 0.0f;
    if (a >= 0 && b >= 0 && a < c_stride && b < c_stride) {
        val = c[a * c_stride + b];
    }
    if (f) {
        f[x] = val;
    }
    return ans + 0.25f * val;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_028_codenet_snip(const _Float16 *restrict v, int n, int x, const float *restrict c, int c_stride, float *restrict f) {
    if (n <= 0 || x <= 0 || x > n || c_stride <= 0) {
        return 0.0f;
    }
    int idx = n - x;
    float s = (float)v[idx];
    size_t N = (size_t)n;
    size_t split = (size_t)idx;

    size_t vlmax = __riscv_vsetvl_e16m4(N);
    vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(s, vlmax);
    vuint32m8_t vacc_a = __riscv_vmv_v_x_u32m8(0, vlmax);
    vuint32m8_t vacc_b = __riscv_vmv_v_x_u32m8(0, vlmax);

    for (size_t i = 0; i < split;) {
        size_t vl = __riscv_vsetvl_e16m4(split - i);
        vfloat16m4_t vh = __riscv_vle16_v_f16m4(v + i, vl);
        vfloat32m8_t vf = __riscv_vfwcvt_f_f_v_f32m8(vh, vl);

        vbool4_t mgt = __riscv_vmfgt_vv_f32m8_b4(vf, vmax, vl);
        vmax = __riscv_vmerge_vvm_f32m8(vmax, vf, mgt, vl);

        vbool4_t meq = __riscv_vmfeq_vf_f32m8_b4(vf, s, vl);
        vuint32m8_t inc =
            __riscv_vmerge_vvm_u32m8(__riscv_vmv_v_x_u32m8(0, vl), __riscv_vmv_v_x_u32m8(1, vl), meq, vl);
        vacc_a = __riscv_vadd_vv_u32m8(vacc_a, inc, vl);
        i += vl;
    }
    for (size_t i = split; i < N;) {
        size_t vl = __riscv_vsetvl_e16m4(N - i);
        vfloat16m4_t vh = __riscv_vle16_v_f16m4(v + i, vl);
        vfloat32m8_t vf = __riscv_vfwcvt_f_f_v_f32m8(vh, vl);

        vbool4_t mgt = __riscv_vmfgt_vv_f32m8_b4(vf, vmax, vl);
        vmax = __riscv_vmerge_vvm_f32m8(vmax, vf, mgt, vl);

        vbool4_t meq = __riscv_vmfeq_vf_f32m8_b4(vf, s, vl);
        vuint32m8_t inc =
            __riscv_vmerge_vvm_u32m8(__riscv_vmv_v_x_u32m8(0, vl), __riscv_vmv_v_x_u32m8(1, vl), meq, vl);
        vacc_a = __riscv_vadd_vv_u32m8(vacc_a, inc, vl);
        vacc_b = __riscv_vadd_vv_u32m8(vacc_b, inc, vl);
        i += vl;
    }

    vuint32m1_t red_a = __riscv_vredsum_vs_u32m8_u32m1(vacc_a, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
    vuint32m1_t red_b = __riscv_vredsum_vs_u32m8_u32m1(vacc_b, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
    int a = (int)__riscv_vmv_x_s_u32m1_u32(red_a);
    int b = (int)__riscv_vmv_x_s_u32m1_u32(red_b);

    vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(s, vlmax);
    vfloat32m1_t vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
    float ans = __riscv_vfmv_f_s_f32m1_f32(vred);
    float val = 0.0f;
    if (a >= 0 && b >= 0 && a < c_stride && b < c_stride) {
        val = c[a * c_stride + b];
    }
    if (f) {
        f[x] = val;
    }
    return ans + 0.25f * val;
}
