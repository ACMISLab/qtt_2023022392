/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0019
 * Dataset record id: seed_021_codenet_snippet_1c8c00427eb66cc4
 * sample_id: seed_021_codenet_snippet_1c8c00427eb66cc4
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
int seed_fn_021_codenet_snip(const _Float16 *restrict v, int n, int A, float *restrict mean_out) {
    if (n <= 0 || A <= 0) {
        if (mean_out) {
            *mean_out = 0.0f;
        }
        return -1;
    }
    if (A > n) {
        A = n;
    }
    float s = 0.0f;
    for (int i = 0; i < A; i++) {
        float x = (float)v[i];
        s += x;
    }
    float m = s / (float)A;
    if (mean_out) {
        *mean_out = m;
    }
    float pivot = (float)v[A - 1];
    int l = 0;
    while (l < n) {
        float x = (float)v[l];
        if (!(x > pivot)) {
            break;
        }
        l++;
    }
    return l;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_021_codenet_snip(const _Float16 *restrict v, int n, int A, float *restrict mean_out) {
    if (n <= 0 || A <= 0) {
        if (mean_out) {
            *mean_out = 0.0f;
        }
        return -1;
    }
    if (A > n) {
        A = n;
    }

    size_t avl = (size_t)A;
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

    float m = s / (float)A;
    if (mean_out) {
        *mean_out = m;
    }

    float pivot = (float)v[A - 1];
    int l = 0;
    while (l < n) {
        float x = (float)v[l];
        if (!(x > pivot)) {
            break;
        }
        l++;
    }
    return l;
}
