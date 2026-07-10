/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0101
 * Dataset record id: seed_117_codenet_snippet_e01bec33591c49b0
 * sample_id: seed_117_codenet_snippet_e01bec33591c49b0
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
float seed_fn_117_codenet_snip(const _Float16 *restrict arr, int n, int a, int b, float *restrict memo) {
    int W = n + 1;
    int i;
    float res;

    if (a < 0) a = 0;
    if (a > n) a = n;
    if (b < 0) b = 0;
    if (b > n) b = n;

    if (b == 0) {
        res = 1.0f;
        for (i = a; i < n; ++i) {
            float x = (float)arr[i];
            res *= (1.0f - x);
        }
        memo[a * W + b] = res;
        return res;
    }

    res = 0.0f;
    for (i = 0; i < b && (a + i) < n; ++i) {
        float x = (float)arr[a + i];
        res += x;
    }
    memo[a * W + b] = res;
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_117_codenet_snip(const _Float16 *restrict arr, int n, int a, int b, float *restrict memo) {
    int W = n + 1;
    float res;

    if (a < 0) a = 0;
    if (a > n) a = n;
    if (b < 0) b = 0;
    if (b > n) b = n;

    if (b == 0) {
        res = 1.0f;
        int len = n - a;
        if (len > 0) {
            const _Float16 *p = arr + a;
            size_t count = (size_t)len;
            size_t vlmax = __riscv_vsetvl_e16m1(count);
            vfloat32m2_t vacc = __riscv_vfmv_v_f_f32m2(1.0f, vlmax);

            size_t off = 0;
            while (count - off >= vlmax) {
                vfloat16m1_t vx16 = __riscv_vle16_v_f16m1(p + off, vlmax);
                vfloat32m2_t vx = __riscv_vfwcvt_f_f_v_f32m2(vx16, vlmax);
                vfloat32m2_t v1mx = __riscv_vfrsub_vf_f32m2(vx, 1.0f, vlmax);
                vacc = __riscv_vfmul_vv_f32m2(vacc, v1mx, vlmax);
                off += vlmax;
            }
            if (off < count) {
                size_t tail = count - off;
                vfloat16m1_t vx16 = __riscv_vle16_v_f16m1(p + off, tail);
                vfloat32m2_t vx = __riscv_vfwcvt_f_f_v_f32m2(vx16, tail);
                vfloat32m2_t v1mx = __riscv_vfrsub_vf_f32m2(vx, 1.0f, tail);
                vacc = __riscv_vfmul_vv_f32m2_tu(vacc, vacc, v1mx, tail);
            }

            float prod = 1.0f;
            vfloat32m2_t vtmp = vacc;
            for (size_t k = 0; k < vlmax; ++k) {
                prod *= __riscv_vfmv_f_s_f32m2_f32(vtmp);
                vtmp = __riscv_vslidedown_vx_f32m2(vtmp, 1, vlmax);
            }
            res = prod;
        }
        memo[a * W + b] = res;
        return res;
    }

    res = 0.0f;
    int max_i = b;
    int avail = n - a;
    if (max_i > avail) max_i = avail;
    if (max_i > 0) {
        const _Float16 *p = arr + a;
        size_t count = (size_t)max_i;
        size_t vlmax = __riscv_vsetvl_e16m1(count);
        vfloat32m2_t vacc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

        size_t off = 0;
        while (count - off >= vlmax) {
            vfloat16m1_t vx16 = __riscv_vle16_v_f16m1(p + off, vlmax);
            vfloat32m2_t vx = __riscv_vfwcvt_f_f_v_f32m2(vx16, vlmax);
            vacc = __riscv_vfadd_vv_f32m2(vacc, vx, vlmax);
            off += vlmax;
        }
        if (off < count) {
            size_t tail = count - off;
            vfloat16m1_t vx16 = __riscv_vle16_v_f16m1(p + off, tail);
            vfloat32m2_t vx = __riscv_vfwcvt_f_f_v_f32m2(vx16, tail);
            vacc = __riscv_vfadd_vv_f32m2_tu(vacc, vacc, vx, tail);
        }

        vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m2_f32m1(vacc, v0, vlmax);
        res = __riscv_vfmv_f_s_f32m1_f32(vred);
    }
    memo[a * W + b] = res;
    return res;
}
