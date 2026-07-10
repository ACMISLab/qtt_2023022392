/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0021
 * Dataset record id: seed_023_codenet_snippet_ab244bcd8291d3e5
 * sample_id: seed_023_codenet_snippet_ab244bcd8291d3e5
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
int seed_fn_023_codenet_snip(const _Float16 *restrict v, int n, int a, float *restrict ans0_out, int *restrict bgn_out, int *restrict end_out) {
    if (n <= 0 || a <= 0) {
        if (ans0_out) {
            *ans0_out = 0.0f;
        }
        if (bgn_out) {
            *bgn_out = -1;
        }
        if (end_out) {
            *end_out = -1;
        }
        return 0;
    }
    if (a > n) {
        a = n;
    }
    float s = 0.0f;
    int bgn = -1;
    float pivot = (float)v[a - 1];
    for (int i = 0; i < a; i++) {
        float x = (float)v[i];
        s += x;
        if (bgn < 0 && x == pivot) {
            bgn = i;
        }
    }
    int cnt0 = 0;
    for (int i = bgn; i >= 0 && i < a; i++) {
        float x = (float)v[i];
        if (x != pivot) {
            break;
        }
        cnt0++;
    }
    float ans0 = s / (float)a;
    int end = a - 1;
    if (ans0_out) {
        *ans0_out = ans0;
    }
    if (bgn_out) {
        *bgn_out = bgn;
    }
    if (end_out) {
        *end_out = end;
    }
    return cnt0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_023_codenet_snip(const _Float16 *restrict v, int n, int a, float *restrict ans0_out, int *restrict bgn_out,
                             int *restrict end_out) {
    if (n <= 0 || a <= 0) {
        if (ans0_out) {
            *ans0_out = 0.0f;
        }
        if (bgn_out) {
            *bgn_out = -1;
        }
        if (end_out) {
            *end_out = -1;
        }
        return 0;
    }
    if (a > n) {
        a = n;
    }
    float pivot = (float)v[a - 1];
    int bgn = -1;
    for (int i = 0; i < a; i++) {
        float x = (float)v[i];
        if (bgn < 0 && x == pivot) {
            bgn = i;
        }
    }

    size_t avl = (size_t)a;
    size_t vlmax16 = __riscv_vsetvl_e16mf2(avl);
    size_t vlmax32 = __riscv_vsetvl_e32m1(vlmax16);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax32);
    const _Float16 one = (_Float16)1.0f;

    for (size_t i = 0; i < avl;) {
        size_t vl = __riscv_vsetvl_e16mf2(avl - i);
        vfloat16mf2_t vx = __riscv_vle16_v_f16mf2(v + i, vl);
        vsum = __riscv_vfwmacc_vf_f32m1(vsum, one, vx, vl);
        i += vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax16);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax32);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax32);
    float s = __riscv_vfmv_f_s_f32m1_f32(vred);

    int cnt0 = 0;
    for (int i = bgn; i >= 0 && i < a; i++) {
        float x = (float)v[i];
        if (x != pivot) {
            break;
        }
        cnt0++;
    }
    float ans0 = s / (float)a;
    int end = a - 1;
    if (ans0_out) {
        *ans0_out = ans0;
    }
    if (bgn_out) {
        *bgn_out = bgn;
    }
    if (end_out) {
        *end_out = end;
    }
    return cnt0;
}
