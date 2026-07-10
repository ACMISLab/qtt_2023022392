/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6154
 * Dataset record id: teacher::codenet_90662880195bd52f_simple_seed::whitelist_strict_v1
 * sample_id: codenet_90662880195bd52f_simple_seed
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
int compute_column_match_score(const int *flag, const int *osenbei, int R, int C) {
    int score = 0;
    for (int c = 0; c < C; ++c) {
        int diff = 0;
        for (int r = 0; r < R; ++r) {
            diff += (osenbei[r * C + c] != flag[r]);
        }
        score += (diff > (R - diff)) ? diff : (R - diff);
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_column_match_score(const int *flag, const int *osenbei, int R, int C)
{
    int score = 0;

    for (int c = 0; c < C; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - c));
        vint32m1_t vdiff = __riscv_vmv_v_x_i32m1(0, vl);
        const int *base = osenbei + c;

        for (int r = 0; r < R; ++r) {
            vint32m1_t vrow =
                __riscv_vle32_v_i32m1((const int32_t *)(base + (size_t)r * (size_t)C), vl);
            vbool32_t mism = __riscv_vmsne_vx_i32m1_b32(vrow, flag[r], vl);
            vdiff = __riscv_vadd_vx_i32m1_m(mism, vdiff, 1, vl);
        }

        vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vR, vdiff, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vdiff, vother, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmax, vzero, vl);
        score += __riscv_vmv_x_s_i32m1_i32(vred);

        c += (int)vl;
    }

    return score;
}
