/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0663
 * Dataset record id: teacher::codenet_05ced9e7c1de959b_simple_seed::grounded_direct_v1
 * sample_id: codenet_05ced9e7c1de959b_simple_seed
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
int min_flip_score(const int *a, int R, int C) {
    int min_score = R * C;
    for (int i = 0; i < (1 << R); i++) {
        int score = 0;
        for (int c = 0; c < C; c++) {
            int ones = 0;
            for (int r = 0; r < R; r++) {
                int v = a[r * C + c];
                if ((i >> r) & 1) v = 1 - v;
                ones += v;
            }
            score += (ones < (R - ones)) ? ones : (R - ones);
        }
        if (score < min_score) min_score = score;
    }
    return min_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_flip_score(const int *a, int R, int C)
{
    int min_score = R * C;
    int masks = 1 << R;

    for (int i = 0; i < masks; ++i) {
        int score = 0;

        if (C > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
            vint32m1_t vscore_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int c = 0; c < C; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(C - c));
                vint32m1_t ones_v = __riscv_vmv_v_x_i32m1(0, vl);

                for (int r = 0; r < R; ++r) {
                    const int32_t *rowp = (const int32_t *)(a + r * C + c);
                    vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
                    if ((i >> r) & 1) {
                        v = __riscv_vrsub_vx_i32m1(v, 1, vl);
                    }
                    ones_v = __riscv_vadd_vv_i32m1(ones_v, v, vl);
                }

                vint32m1_t vother = __riscv_vrsub_vx_i32m1(ones_v, R, vl);
                vint32m1_t vmin = __riscv_vmin_vv_i32m1(ones_v, vother, vl);
                vscore_acc = __riscv_vadd_vv_i32m1(vscore_acc, vmin, vl);

                c += (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vscore_acc, vzero, vlmax);
            int32_t tmp[1];
            __riscv_vse32_v_i32m1(tmp, vsum, 1);
            score = (int)tmp[0];
        }

        if (score < min_score) {
            min_score = score;
        }
    }

    return min_score;
}
