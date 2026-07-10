/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4395
 * Dataset record id: teacher::codenet_a9a63e47c14cea68_variant_b::grounded_direct_v1
 * sample_id: codenet_a9a63e47c14cea68_variant_b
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
int count_target_2x2_in_tiles(const int *matrix, int rows, int cols, int target) {
    int count = 0;
    const int tile_h = 4;
    const int tile_w = 4;

    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    for (int bi = 0; bi < rows - 1; bi += tile_h) {
        int i_end = bi + tile_h;
        if (i_end > rows - 1) {
            i_end = rows - 1;
        }

        for (int bj = 0; bj < cols - 1; bj += tile_w) {
            int j_end = bj + tile_w;
            if (j_end > cols - 1) {
                j_end = cols - 1;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int sum = 0;

                    for (int di = 0; di < 2; ++di) {
                        int base = (i + di) * cols + j;
                        for (int dj = 0; dj < 2; ++dj) {
                            sum += matrix[base + dj];
                        }
                    }

                    if (sum == target) {
                        ++count;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_2x2_in_tiles(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int limit = cols - 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit);
    vint32m1_t vzero_all = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcount_acc = vzero_all;

    for (int i = 0; i < rows - 1; ++i) {
        int j = 0;
        while (j < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - j));

            const int32_t *row0 = (const int32_t *)(matrix + i * cols + j);
            const int32_t *row1 = (const int32_t *)(matrix + (i + 1) * cols + j);

            vint32m1_t a = __riscv_vle32_v_i32m1(row0, vl);
            vint32m1_t b = __riscv_vle32_v_i32m1(row0 + 1, vl);
            vint32m1_t c = __riscv_vle32_v_i32m1(row1, vl);
            vint32m1_t d = __riscv_vle32_v_i32m1(row1 + 1, vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(a, b, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(c, d, vl);
            vint32m1_t sumv = __riscv_vadd_vv_i32m1(s0, s1, vl);

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(sumv, target, vl);
            vint32m1_t vcount_inc = __riscv_vadd_vx_i32m1(vcount_acc, 1, vl);
            vcount_acc = __riscv_vmerge_vvm_i32m1(vcount_acc, vcount_inc, m_eq, vl);

            j += (int)vl;
        }
    }

    vint32m1_t vcount_sum = __riscv_vredsum_vs_i32m1_i32m1(vcount_acc, vzero_all, vlmax);
    int32_t count32 = 0;
    __riscv_vse32_v_i32m1(&count32, vcount_sum, 1);
    return (int)count32;
}
