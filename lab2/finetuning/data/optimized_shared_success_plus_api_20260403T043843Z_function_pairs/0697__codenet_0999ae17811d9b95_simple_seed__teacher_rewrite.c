/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0697
 * Dataset record id: teacher::codenet_0999ae17811d9b95_simple_seed::grounded_direct_v1
 * sample_id: codenet_0999ae17811d9b95_simple_seed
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
int update_score_clear_runs(int H, int x[restrict static H][5], int score)
{
    for (int j = 0; j < H; ++j) {
        x[j][4] = 0;

        int v0 = x[j][0];
        int m0 = (v0 == x[j][1] && v0 == x[j][2] && v0 == x[j][3] && v0 >= 1);
        score += m0 ? v0 * 4 : 0;
        x[j][0] = m0 ? 0 : x[j][0];
        x[j][1] = m0 ? 0 : x[j][1];
        x[j][2] = m0 ? 0 : x[j][2];
        x[j][3] = m0 ? 0 : x[j][3];

        int v1 = x[j][1];
        int m1 = (v1 == x[j][2] && v1 == x[j][3] && v1 == x[j][4] && v1 >= 1);
        score += m1 ? v1 * 4 : 0;
        x[j][1] = m1 ? 0 : x[j][1];
        x[j][2] = m1 ? 0 : x[j][2];
        x[j][3] = m1 ? 0 : x[j][3];
        x[j][4] = m1 ? 0 : x[j][4];
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_score_clear_runs(int H, int x[restrict static H][5], int score)
{
    for (int j = 0; j < H; ++j) {
        x[j][4] = 0;

        int v0 = x[j][0];
        int m0 = (v0 == x[j][1] && v0 == x[j][2] && v0 == x[j][3] && v0 >= 1);
        if (m0) {
            score += v0 * 4;

            int32_t *p = (int32_t *)&x[j][0];
            size_t n = 4;
            size_t vlmax = __riscv_vsetvl_e32m1(n);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
            while (n) {
                size_t vl = __riscv_vsetvl_e32m1(n);
                __riscv_vse32_v_i32m1(p, z, vl);
                p += vl;
                n -= vl;
            }
        }
    }
    return score;
}
