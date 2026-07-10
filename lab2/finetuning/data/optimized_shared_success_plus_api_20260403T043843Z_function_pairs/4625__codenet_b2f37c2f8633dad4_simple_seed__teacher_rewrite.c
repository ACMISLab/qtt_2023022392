/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4625
 * Dataset record id: teacher::codenet_b2f37c2f8633dad4_simple_seed::grounded_direct_v1
 * sample_id: codenet_b2f37c2f8633dad4_simple_seed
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
int max_osenbei_after_row_flips(const int *osenbei, int R, int C) {
    int best = 0;
    for (int i = 0; i < (1 << R); i++) {
        int osenbei_count = 0;
        for (int j = 0; j < R; j++) {
            int flip = (i & (1 << j)) != 0;
            for (int k = 0; k < C; k++) {
                int v = osenbei[j * C + k];
                osenbei_count += flip ? (1 - v) : v;
            }
        }
        if (osenbei_count > best) best = osenbei_count;
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_osenbei_after_row_flips(const int *osenbei, int R, int C)
{
    int best = 0;
    int masks = 1 << R;

    if (R <= 0 || C <= 0)
        return 0;

    const size_t vl = __riscv_vsetvl_e32m1((size_t)C);
    const int vstep = (int)vl;

    for (int i = 0; i < masks; i++) {
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
        int tail_sum = 0;

        for (int j = 0; j < R; j++) {
            int flip = (i & (1 << j)) != 0;
            const int32_t *row = (const int32_t *)(osenbei + j * C);

            int k = 0;
            int limit = (C / vstep) * vstep;
            for (; k < limit; k += vstep) {
                vint32m1_t v = __riscv_vle32_v_i32m1(row + k, vl);
                if (flip) {
                    v = __riscv_vmul_vx_i32m1(v, -1, vl);
                    v = __riscv_vadd_vx_i32m1(v, 1, vl);
                }
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            }
            for (; k < C; ++k) {
                int v = row[k];
                tail_sum += flip ? (1 - v) : v;
            }
        }

        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, acc, vl);
        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, red, (size_t)1);
        int osenbei_count = (int)sum + tail_sum;

        if (osenbei_count > best)
            best = osenbei_count;
    }

    return best;
}
