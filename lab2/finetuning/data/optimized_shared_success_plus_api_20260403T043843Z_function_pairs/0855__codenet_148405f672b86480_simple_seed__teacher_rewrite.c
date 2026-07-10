/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0855
 * Dataset record id: teacher::codenet_148405f672b86480_simple_seed::grounded_direct_v1
 * sample_id: codenet_148405f672b86480_simple_seed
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
int find_min_nonzero_row_sum(const int *d, int rows, int cols, int inf, int *num) {
    int mini = inf;
    int sum = 0;
    int best_row = -1;
    for (int idx = 0; idx < rows * cols; ++idx) {
        int v = *(d + idx);
        if (v != inf) {
            sum += v;
        }
        if ((idx + 1) % cols == 0) {
            if (sum != 0 && sum < mini) {
                mini = sum;
                best_row = idx / cols;
            }
            sum = 0;
        }
    }
    if (num != 0) {
        *num = best_row;
    }
    return mini;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_min_nonzero_row_sum(const int *d, int rows, int cols, int inf, int *num)
{
    int mini = inf;
    int best_row = -1;

    if (rows <= 0 || cols <= 0) {
        if (num != 0) {
            *num = -1;
        }
        return mini;
    }

    const int32_t *base = (const int32_t *)(const void *)d;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        const int32_t *rowp = base + (ptrdiff_t)r * (ptrdiff_t)cols;
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp + c, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, (int32_t)inf, vl);
            vsum = __riscv_vadd_vv_i32m1_m(m, vsum, v, vl);
            c += (int)vl;
        }

        vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        int32_t sum32 = 0;
        __riscv_vse32_v_i32m1(&sum32, vres, 1);
        int sum = (int)sum32;

        if (sum != 0 && sum < mini) {
            mini = sum;
            best_row = r;
        }
    }

    if (num != 0) {
        *num = best_row;
    }
    return mini;
}
