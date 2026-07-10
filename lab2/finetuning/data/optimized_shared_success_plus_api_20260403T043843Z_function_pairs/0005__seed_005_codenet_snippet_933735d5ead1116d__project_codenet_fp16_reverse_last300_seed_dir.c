/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0005
 * Dataset record id: seed_005_codenet_snippet_933735d5ead1116d
 * sample_id: seed_005_codenet_snippet_933735d5ead1116d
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
float seed_fn_005_codenet_snip(const _Float16 *restrict a, int n) {
    float mean = 0.0f;
    int i;
    if (n <= 0) return 0.0f;
    for (i = 0; i < n; i++) {
        float v = (float)a[i];
        mean += v;
    }
    mean /= (float)n;
    return mean;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_005_codenet_snip(const _Float16 *restrict a, int n) {
    if (n <= 0) return 0.0f;
    size_t vlmax = __riscv_vsetvl_e32m4((size_t)n);
    vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m2((size_t)(n - i));
        vfloat16m2_t v16 = __riscv_vle16_v_f16m2(a + i, vl);
        vfloat32m4_t v32 = __riscv_vfwcvt_f_f_v_f32m4(v16, vl);
        vl = __riscv_vsetvl_e32m4(vl);
        vacc = __riscv_vfadd_vv_f32m4(vacc, v32, vl);
        i += (int)vl;
    }
    (void)__riscv_vsetvl_e32m1(1);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    size_t vlred = __riscv_vsetvl_e32m4(vlmax);
    vfloat32m1_t vres = __riscv_vfredosum_vs_f32m4_f32m1(vacc, vzero, vlred);
    float sum = __riscv_vfmv_f_s_f32m1_f32(vres);
    return sum / (float)n;
}
