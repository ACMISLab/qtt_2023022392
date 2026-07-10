/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1169
 * Dataset record id: teacher::codenet_29b0a670ac51736a_simple_seed::grounded_direct_v1
 * sample_id: codenet_29b0a670ac51736a_simple_seed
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
int clear_row_match5(int f[restrict static 5][5], int y, int x, int *restrict point) {
    int res = 0;
    if (y >= 0 && y < 5 && x >= 2 && x < 5 &&
        f[y][x] != 0 &&
        f[y][x - 2] == f[y][x] &&
        f[y][x - 1] == f[y][x]) {
        res = 1;
        int dx = 1;
        while (x + dx < 5 && f[y][x] == f[y][x + dx]) {
            ++dx;
        }
        *point += f[y][x] * (dx + 2);
        for (int ex = x - 2; ex < x + dx; ++ex) {
            f[y][ex] = 0;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_row_match5(int f[restrict static 5][5], int y, int x, int *restrict point)
{
    int res = 0;
    if (y >= 0 && y < 5 && x >= 2 && x < 5 &&
        f[y][x] != 0 &&
        f[y][x - 2] == f[y][x] &&
        f[y][x - 1] == f[y][x]) {
        res = 1;

        int dx = 1;
        while (x + dx < 5 && f[y][x] == f[y][x + dx]) {
            ++dx;
        }

        *point += f[y][x] * (dx + 2);

        int32_t *base = (int32_t *)&f[y][x - 2];
        size_t n = (size_t)(dx + 2);
        while (n) {
            size_t vl = __riscv_vsetvl_e32m1(n);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(base, z, vl);
            base += vl;
            n -= vl;
        }
    }
    return res;
}
