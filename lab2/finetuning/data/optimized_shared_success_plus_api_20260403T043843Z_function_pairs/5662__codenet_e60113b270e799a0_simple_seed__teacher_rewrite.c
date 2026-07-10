/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5662
 * Dataset record id: teacher::codenet_e60113b270e799a0_simple_seed::grounded_direct_v1
 * sample_id: codenet_e60113b270e799a0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int max_column_score_after_row_flips(const int *a, int R, int C) {
    int best = 0;
    int total_masks = 1 << R;

    for (int i = 0; i < total_masks; i++) {
        int score = 0;
        for (int j = 0; j < C; j++) {
            int column_sum = 0;
            for (int r = 0; r < R; r++) {
                int v = a[r * C + j];
                if ((i >> r) & 1) v = 1 - v;
                column_sum += v;
            }
            score += (column_sum > (R - column_sum)) ? column_sum : (R - column_sum);
        }
        if (score > best) best = score;
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_column_score_after_row_flips(const int *a, int R, int C)
{
    int best = 0;
    int total_masks = 1 << R;

    size_t vlmax = __riscv_vsetvlmax_e32m8();
    for (int i = 0; i < total_masks; i++) {
        vint32m8_t vscore = __riscv_vmv_v_x_i32m8(0, vlmax);

        for (int c = 0; c < C; ) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(C - c));
            vint32m8_t acc = __riscv_vmv_v_x_i32m8(0, vl);

            for (int r = 0; r < R; r++) {
                const int32_t *rowp = (const int32_t *)(a + r * C + c);
                vint32m8_t v = __riscv_vle32_v_i32m8(rowp, vl);

                if ((i >> r) & 1) {
                    v = __riscv_vneg_v_i32m8(v, vl);
                    v = __riscv_vadd_vx_i32m8(v, 1, vl);
                }

                acc = __riscv_vadd_vv_i32m8(acc, v, vl);
            }

            vint32m8_t other = __riscv_vsub_vv_i32m8(__riscv_vmv_v_x_i32m8(R, vl), acc, vl);
            vint32m8_t vmax = __riscv_vmax_vv_i32m8(acc, other, vl);
            vscore = __riscv_vadd_vv_i32m8(vscore, vmax, vl);
            c += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m8_i32m1(vscore, vzero, vlmax);
        int score = __riscv_vmv_x_s_i32m1_i32(vred);
        if (score > best) best = score;
    }

    return best;
}
