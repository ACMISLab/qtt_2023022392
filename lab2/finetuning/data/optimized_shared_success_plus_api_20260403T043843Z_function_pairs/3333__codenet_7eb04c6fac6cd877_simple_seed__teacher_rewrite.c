/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3333
 * Dataset record id: teacher::codenet_7eb04c6fac6cd877_simple_seed::grounded_direct_v1
 * sample_id: codenet_7eb04c6fac6cd877_simple_seed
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
void update_answer_if_done(int row, int r, int c, const int *f, int *ans) {
    if (row != r + 1) return;
    int score = 0;
    for (int col = 1; col <= c; ++col) {
        int ones = 0;
        for (int rr = 1; rr <= r; ++rr) {
            if (f[rr * (c + 1) + col] == 1) ones++;
        }
        int best = ones > (r - ones) ? ones : (r - ones);
        score += best;
    }
    if (score > *ans) *ans = score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_answer_if_done(int row, int r, int c, const int *f, int *ans)
{
    if (row != r + 1) return;

    int score = 0;
    if (c <= 0 || r <= 0) {
        if (score > *ans) *ans = score;
        return;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    int vlmax_i = (int)vlmax;

    vint32m1_t score_v = __riscv_vmv_v_x_i32m1(0, vlmax);

    int col = 1;
    int vec_cols = (vlmax_i > 0) ? (c - (c % vlmax_i)) : 0;
    for (; col <= vec_cols; col += vlmax_i) {
        __riscv_vsetvl_e32m1(vlmax);

        vint32m1_t ones_v = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int rr = 1; rr <= r; ++rr) {
            const int32_t *row_base = (const int32_t *)(f + rr * (c + 1) + col);
            vint32m1_t v = __riscv_vle32_v_i32m1(row_base, vlmax);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);
            ones_v = __riscv_vadd_vx_i32m1_m(m, ones_v, 1, vlmax);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vlmax);
        vint32m1_t other_v = __riscv_vsub_vv_i32m1(vr, ones_v, vlmax);
        vint32m1_t best_v = __riscv_vmax_vv_i32m1(ones_v, other_v, vlmax);

        score_v = __riscv_vadd_vv_i32m1(score_v, best_v, vlmax);
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(score_v, vzero, vlmax);
    score = (int)__riscv_vmv_x_s_i32m1_i32(vsum);

    for (; col <= c; ++col) {
        int ones = 0;
        for (int rr = 1; rr <= r; ++rr) {
            ones += (f[rr * (c + 1) + col] == 1);
        }
        int other = r - ones;
        score += (ones > other) ? ones : other;
    }

    if (score > *ans) *ans = score;
}
