/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0022
 * Dataset record id: seed_024_codenet_snippet_9aa23c3e12a63f39
 * sample_id: seed_024_codenet_snippet_9aa23c3e12a63f39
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
int seed_fn_024_codenet_snip(const _Float16 *restrict a, int n, int A, float *restrict avg_out) {
    if (n <= 0 || A <= 0) {
        if (avg_out) {
            *avg_out = 0.0f;
        }
        return 0;
    }
    if (A > n) {
        A = n;
    }
    float sum = 0.0f;
    for (int i = 0; i < A; i++) {
        float x = (float)a[i];
        sum += x;
    }
    float avg = sum / (float)A;
    if (avg_out) {
        *avg_out = avg;
    }
    int cond = 0;
    if (A >= n) {
        cond = 1;
    } else {
        float xA = (float)a[A];
        float x0 = (float)a[0];
        if (xA != x0) {
            cond = 1;
        }
    }
    return cond;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_024_codenet_snip(const _Float16 *restrict a, int n, int A, float *restrict avg_out) {
    if (n <= 0 || A <= 0) {
        if (avg_out) {
            *avg_out = 0.0f;
        }
        return 0;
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
        vfloat16mf2_t vx = __riscv_vle16_v_f16mf2(a + i, vl);
        vsum = __riscv_vfwmacc_vf_f32m1(vsum, one, vx, vl);
        i += vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax16);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax32);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax32);
    float sum = __riscv_vfmv_f_s_f32m1_f32(vred);

    float avg = sum / (float)A;
    if (avg_out) {
        *avg_out = avg;
    }
    int cond = 0;
    if (A >= n) {
        cond = 1;
    } else {
        float xA = (float)a[A];
        float x0 = (float)a[0];
        if (xA != x0) {
            cond = 1;
        }
    }
    return cond;
}
