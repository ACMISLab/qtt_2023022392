/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3999
 * Dataset record id: teacher::codenet_99f6291bca4c032f_simple_seed::grounded_direct_v1
 * sample_id: codenet_99f6291bca4c032f_simple_seed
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
int count_two_step_neighbors(const int *grid, int rows, int cols, int y, int x) {
    int count = 0;
    if (y < 0 || y >= rows || x < 0 || x >= cols) return 0;
    if (grid[y * cols + x] == 0) return 0;
    count = 1;
    for (int step = 0; step < 2; step++) {
        int ny = y + (step == 0);
        int nx = x + (step == 1);
        if (ny < rows && nx < cols && grid[ny * cols + nx] != 0) count++;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_two_step_neighbors(const int *grid, int rows, int cols, int y, int x)
{
    if (y < 0 || y >= rows || x < 0 || x >= cols) return 0;

    const int *base = grid + (y * cols + x);
    if (base[0] == 0) return 0;

    int32_t flags[2];
    flags[0] = (y + 1 < rows) && (grid[(y + 1) * cols + x] != 0);
    flags[1] = (x + 1 < cols) && (base[1] != 0);

    size_t vl = __riscv_vsetvl_e32m1(2);
    vint32m1_t v = __riscv_vle32_v_i32m1(flags, vl);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v, acc, vl);
    int32_t sum_flags = __riscv_vmv_x_s_i32m1_i32(red);

    return 1 + (int)sum_flags;
}
