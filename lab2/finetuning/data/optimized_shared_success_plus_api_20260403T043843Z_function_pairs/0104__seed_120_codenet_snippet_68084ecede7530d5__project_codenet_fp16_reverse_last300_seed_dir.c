/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0104
 * Dataset record id: seed_120_codenet_snippet_68084ecede7530d5
 * sample_id: seed_120_codenet_snippet_68084ecede7530d5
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
float seed_fn_120_codenet_snip(const _Float16 *restrict a, int n, int k, float *restrict mem) {
    if (n < 0 || k < 0 || k > n) {
        return 0.0f;
    }

    int stride = n + 1;
    for (int i = 0; i <= n; ++i) {
        for (int j = 0; j <= n; ++j) {
            mem[i * stride + j] = 0.0f;
        }
    }
    mem[0] = 1.0f;

    for (int i = 1; i <= n; ++i) {
        float pi = (float)a[i - 1];
        mem[i * stride + 0] = mem[(i - 1) * stride + 0] * (1.0f - pi);
        int upto = i < k ? i : k;
        for (int j = 1; j <= upto; ++j) {
            mem[i * stride + j] = mem[(i - 1) * stride + j] * (1.0f - pi)
                              + mem[(i - 1) * stride + (j - 1)] * pi;
        }
    }
    return mem[n * stride + k];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_120_codenet_snip(const _Float16 *restrict a, int n, int k, float *restrict mem) {
    if (n < 0 || k < 0 || k > n) {
        return 0.0f;
    }

    int stride = n + 1;
    int total = stride * stride;
    if (total > 0) {
        size_t idx = 0;
        size_t total_sz = (size_t)total;
        while (idx < total_sz) {
            size_t vl = __riscv_vsetvl_e32m1(total_sz - idx);
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(mem + idx, vz, vl);
            idx += vl;
        }
    }
    mem[0] = 1.0f;

    for (int i = 1; i <= n; ++i) {
        float pi = (float)a[i - 1];
        float pim1 = 1.0f - pi;
        float *curr = mem + (size_t)i * (size_t)stride;
        float *prev = mem + (size_t)(i - 1) * (size_t)stride;

        curr[0] = prev[0] * pim1;
        int upto = i < k ? i : k;
        int j = 1;
        while (j <= upto) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(upto + 1 - j));
            vfloat32m1_t vprev_j = __riscv_vle32_v_f32m1(prev + j, vl);
            vfloat32m1_t vprev_jm1 = __riscv_vle32_v_f32m1(prev + (j - 1), vl);
            vfloat32m1_t vres = __riscv_vfmul_vf_f32m1(vprev_j, pim1, vl);
            vres = __riscv_vfmacc_vf_f32m1(vres, pi, vprev_jm1, vl);
            __riscv_vse32_v_f32m1(curr + j, vres, vl);
            j += (int)vl;
        }
    }
    return mem[(size_t)n * (size_t)stride + (size_t)k];
}
