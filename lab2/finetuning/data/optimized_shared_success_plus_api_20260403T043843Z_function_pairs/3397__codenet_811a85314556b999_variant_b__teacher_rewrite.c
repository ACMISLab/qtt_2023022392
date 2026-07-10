/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3397
 * Dataset record id: teacher::codenet_811a85314556b999_variant_b::grounded_direct_v1
 * sample_id: codenet_811a85314556b999_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_2x2_neighborhood_matches(const int *matrix, int rows, int cols, int target) {
    int i, j, di, dj;
    int matches = 0;

    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    for (i = 0; i <= rows - 2; i++) {
        for (j = 0; j <= cols - 2; j++) {
            int sum = 0;
            for (di = 0; di < 2; di++) {
                int base = (i + di) * cols + j;
                for (dj = 0; dj < 2; dj++) {
                    sum += matrix[base + dj];
                }
            }
            if (sum == target) {
                matches++;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_2x2_neighborhood_matches(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int span = cols - 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)span);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i <= rows - 2; ++i) {
        const int *row0 = matrix + i * cols;
        const int *row1 = matrix + (i + 1) * cols;
        int j = 0;

        while (j + (int)vlmax <= span) {
            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + j), vlmax);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + j + 1), vlmax);
            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + j), vlmax);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + j + 1), vlmax);

            vint32m1_t top = __riscv_vadd_vv_i32m1(a0, a1, vlmax);
            vint32m1_t bot = __riscv_vadd_vv_i32m1(b0, b1, vlmax);
            vint32m1_t sum = __riscv_vadd_vv_i32m1(top, bot, vlmax);

            vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(sum, target, vlmax);
            vacc = __riscv_vadd_vx_i32m1_m(eq, vacc, 1, vlmax);

            j += (int)vlmax;
        }

        if (j < span) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(span - j));

            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + j), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + j + 1), vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + j), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + j + 1), vl);

            vint32m1_t top = __riscv_vadd_vv_i32m1(a0, a1, vl);
            vint32m1_t bot = __riscv_vadd_vv_i32m1(b0, b1, vl);
            vint32m1_t sum = __riscv_vadd_vv_i32m1(top, bot, vl);

            vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(sum, target, vl);
            vacc = __riscv_vadd_vx_i32m1_m(eq, vacc, 1, vl);
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
