/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0186
 * Dataset record id: seed_204_codenet_snippet_c3d34a463fcb2511
 * sample_id: seed_204_codenet_snippet_c3d34a463fcb2511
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
float seed_fn_204_codenet_snip(const _Float16 *restrict a, int x, int y, int m) {
    float z = 0.0f;
    int bx = x * m;
    int by = y * m;
    for (int i = 0; i < m; i++) {
        float vx = (float)a[bx + i];
        float vy = (float)a[by + i];
        float d = vx - vy;
        if (d < 0.0f) {
            d = -d;
        }
        z += d * d;
    }
    return z;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_204_codenet_snip(const _Float16 *restrict a, int x, int y, int m) {
    int bx = x * m;
    int by = y * m;
    if (m <= 0) {
        return 0.0f;
    }

    const _Float16 *ax = a + bx;
    const _Float16 *ay = a + by;

    const size_t n = (size_t)m;
    const size_t vlmax = __riscv_vsetvl_e16m1(n);
    vfloat32m2_t vacc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    for (size_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e16m1(n - i);

        const vfloat16m1_t vx_h = __riscv_vle16_v_f16m1(ax + i, vl);
        const vfloat16m1_t vy_h = __riscv_vle16_v_f16m1(ay + i, vl);

        const vfloat32m2_t vx = __riscv_vfwcvt_f_f_v_f32m2(vx_h, vl);
        const vfloat32m2_t vy = __riscv_vfwcvt_f_f_v_f32m2(vy_h, vl);
        const vfloat32m2_t diff = __riscv_vfsub_vv_f32m2(vx, vy, vl);
        vacc = __riscv_vfmacc_vv_f32m2(vacc, diff, diff, vl);
        i += vl;
    }

    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    const vfloat32m1_t sumv = __riscv_vfredusum_vs_f32m2_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(sumv);
}
