/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0190
 * Dataset record id: seed_208_codenet_snippet_9edfb0052c8e9dae
 * sample_id: seed_208_codenet_snippet_9edfb0052c8e9dae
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
float seed_fn_208_codenet_snip(const _Float16 *restrict vec, int n, float *restrict work) {
    if (n <= 0) {
        return 0.0f;
    }
    for (int i = 0; i < n; i++) {
        work[i] = (float)vec[i];
    }
    for (int i = 1; i < n; i++) {
        float key = work[i];
        int j = i - 1;
        while (j >= 0 && work[j] > key) {
            work[j + 1] = work[j];
            j--;
        }
        work[j + 1] = key;
    }
    if (n == 1) {
        return work[0];
    }
    float ans = 0.5f * (work[0] + work[1]);
    for (int i = 2; i < n; i++) {
        ans = 0.5f * (ans + work[i]);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_208_codenet_snip(const _Float16 *restrict vec, int n, float *restrict work) {
    if (n <= 0) {
        return 0.0f;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e16m2((size_t)(n - i));
        vfloat16m2_t v16 = __riscv_vle16_v_f16m2(vec + i, vl);
        vfloat32m4_t v32 = __riscv_vfwcvt_f_f_v_f32m4(v16, vl);
        vl = __riscv_vsetvl_e32m4(vl);
        __riscv_vse32_v_f32m4(work + i, v32, vl);
        i += (int)vl;
    }

    for (int i = 1; i < n; i++) {
        float key = work[i];
        int j = i - 1;
        while (j >= 0 && work[j] > key) {
            work[j + 1] = work[j];
            j--;
        }
        work[j + 1] = key;
    }

    if (n == 1) {
        return work[0];
    }

    float ans = 0.5f * (work[0] + work[1]);
    for (int i = 2; i < n; i++) {
        ans = 0.5f * (ans + work[i]);
    }
    return ans;
}
