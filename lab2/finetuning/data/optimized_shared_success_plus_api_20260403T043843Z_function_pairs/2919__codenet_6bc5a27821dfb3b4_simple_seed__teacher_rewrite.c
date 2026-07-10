/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2919
 * Dataset record id: teacher::codenet_6bc5a27821dfb3b4_simple_seed::grounded_direct_v1
 * sample_id: codenet_6bc5a27821dfb3b4_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
void clear_grid_segment(int *grid, int cols, int a, int b, int f, int fixed) {
    int step = (f == 1) ? 1 : cols;
    int idx = (f == 1) ? (fixed * cols + a) : (a * cols + fixed);
    for (int i = a; i <= b; ++i) {
        grid[idx] = 0;
        idx += step;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_grid_segment(int *grid, int cols, int a, int b, int f, int fixed)
{
    if (a > b) {
        return;
    }

    if (f == 1) {
        int idx = fixed * cols + a;
        int n = b - a + 1;
        int32_t *base = (int32_t *)grid;

        while (n > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)n);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1((int32_t)0, vl);
            __riscv_vse32_v_i32m1(base + idx, vz, vl);
            int adv = (int)vl;
            idx += adv;
            n -= adv;
        }
    } else {
        int step = cols;
        int idx = a * cols + fixed;
        int n = b - a + 1;
        int32_t *base = (int32_t *)grid;
        const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);

        while (n > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)n);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1((int32_t)0, vl);
            __riscv_vsse32_v_i32m1(base + idx, byte_stride, vz, vl);
            idx += (int)vl * step;
            n -= (int)vl;
        }
    }
}
