/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6244
 * Dataset record id: teacher::codenet_c5568b1807b1feff_simple_seed::whitelist_strict_v1
 * sample_id: codenet_c5568b1807b1feff_simple_seed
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
void simple_seed(int h, const int field[restrict static h][5], int newfield[restrict static h][5]) {
    for (int y = 0; y < h; ++y) {
        newfield[y][0] = field[y][0];
        newfield[y][4] = field[y][4];
        for (int x = 1; x < 4; ++x) {
            int match = (field[y][x - 1] == field[y][x]) && (field[y][x + 1] == field[y][x]);
            newfield[y][x - 1] -= 1000 * match;
            newfield[y][x] += match ? -1000 : field[y][x];
            newfield[y][x + 1] -= 1000 * match;
        }
        for (int i = 0; i < 5; ++i) {
            newfield[y][i] = (newfield[y][i] < 0) ? 0 : newfield[y][i];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int h, const int field[restrict static h][5], int newfield[restrict static h][5])
{
    for (int y = 0; y < h; ++y) {
        newfield[y][0] = field[y][0];
        newfield[y][4] = field[y][4];

        for (int x = 1; x < 4; ++x) {
            int match = (field[y][x - 1] == field[y][x]) && (field[y][x + 1] == field[y][x]);
            newfield[y][x - 1] -= 1000 * match;
            newfield[y][x] += match ? -1000 : field[y][x];
            newfield[y][x + 1] -= 1000 * match;
        }

        for (int i = 0; i < 5; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(5 - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(const void *)&newfield[y][i], vl);
            v = __riscv_vmax_vx_i32m1(v, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(void *)&newfield[y][i], v, vl);
            i += (int)vl;
        }
    }
}
