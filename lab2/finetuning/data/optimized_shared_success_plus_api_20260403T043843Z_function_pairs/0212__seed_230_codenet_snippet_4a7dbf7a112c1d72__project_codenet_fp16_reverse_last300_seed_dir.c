/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0212
 * Dataset record id: seed_230_codenet_snippet_4a7dbf7a112c1d72
 * sample_id: seed_230_codenet_snippet_4a7dbf7a112c1d72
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
float seed_fn_230_codenet_snip(const _Float16 *restrict vx, const _Float16 *restrict vy, int n, int rounds) {
    float sum = 0.0f;
    int r = 0;
    if (rounds <= 0) return 0.0f;
    do {
        for (int i = 0; i < n - 1; i++) {
            float dx = (float)vx[i] - (float)vx[i + 1];
            float dy = (float)vy[i] - (float)vy[i + 1];
            sum += dx * dx + dy * dy;
        }
        r++;
    } while (r < rounds);
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_230_codenet_snip(const _Float16 *restrict vx, const _Float16 *restrict vy, int n, int rounds) {
    if (rounds <= 0) return 0.0f;
    if (n <= 1) return 0.0f;

    float sum = 0.0f;
    size_t edges = (size_t)(n - 1);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vfloat16mf2_t vzero16 = __riscv_vfmv_v_f_f16mf2((_Float16)0.0f, vlmax);
    vfloat32m1_t vzero32 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int r = 0;
    do {
        vfloat32m1_t vacc = vzero32;
        for (size_t idx = 0; idx < edges; idx += vlmax) {
            size_t remaining = edges - idx;
            vbool32_t mask_n =
                __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            vfloat16mf2_t vx0 =
                __riscv_vle16_v_f16mf2_tumu(mask_n, vzero16, vx + idx, vlmax);
            vfloat16mf2_t vx1 =
                __riscv_vle16_v_f16mf2_tumu(mask_n, vzero16, vx + idx + 1, vlmax);
            vfloat16mf2_t vy0 =
                __riscv_vle16_v_f16mf2_tumu(mask_n, vzero16, vy + idx, vlmax);
            vfloat16mf2_t vy1 =
                __riscv_vle16_v_f16mf2_tumu(mask_n, vzero16, vy + idx + 1, vlmax);

            vfloat32m1_t fx0 = __riscv_vfwcvt_f_f_v_f32m1(vx0, vlmax);
            vfloat32m1_t fx1 = __riscv_vfwcvt_f_f_v_f32m1(vx1, vlmax);
            vfloat32m1_t fy0 = __riscv_vfwcvt_f_f_v_f32m1(vy0, vlmax);
            vfloat32m1_t fy1 = __riscv_vfwcvt_f_f_v_f32m1(vy1, vlmax);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(fx0, fx1, vlmax);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(fy0, fy1, vlmax);
            vfloat32m1_t dx2 = __riscv_vfmul_vv_f32m1(dx, dx, vlmax);
            vfloat32m1_t dy2 = __riscv_vfmul_vv_f32m1(dy, dy, vlmax);
            vfloat32m1_t seg = __riscv_vfadd_vv_f32m1(dx2, dy2, vlmax);
            vacc = __riscv_vfadd_vv_f32m1(vacc, seg, vlmax);
        }

        vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero32, vlmax);
        sum += __riscv_vfmv_f_s_f32m1_f32(vred);
        r++;
    } while (r < rounds);
    return sum;
}
