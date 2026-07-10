/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5789
 * Dataset record id: teacher::codenet_f0ddba614e5630b7_simple_seed::grounded_direct_v1
 * sample_id: codenet_f0ddba614e5630b7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int score_columns_against_mask(const int *senbei, const int *f, int C, int R) {
    int total = 0;
    for (int i = 0; i < C; i++) {
        int diff = 0;
        for (int j = 0; j < R; j++) {
            diff += (*(senbei + i * R + j) ^ f[j]);
        }
        total += (diff > (R - diff)) ? diff : (R - diff);
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_columns_against_mask(const int *senbei, const int *f, int C, int R)
{
    if (C <= 0 || R <= 0) return 0;

    int total = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    for (int i = 0; i < C; i++) {
        const int *row = senbei + i * R;

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int j = 0; j < R; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(R - j));
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
            vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(f + j), vl);
            vint32m1_t vx = __riscv_vxor_vv_i32m1(vrow, vf, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vx, vl);
            j += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
        int diff = (int)__riscv_vmv_x_s_i32m1_i32(vred);
        int other = R - diff;
        total += (diff > other) ? diff : other;
    }
    return total;
}
