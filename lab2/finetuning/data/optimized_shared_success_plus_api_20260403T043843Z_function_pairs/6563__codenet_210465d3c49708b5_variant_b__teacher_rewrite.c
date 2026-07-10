/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6563
 * Dataset record id: teacher::codenet_210465d3c49708b5_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_210465d3c49708b5_variant_b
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
int build_row_unique_neighbor_sums(
    int rows,
    int cols,
    const int matrix[rows][cols],
    int unique_vals[rows][cols],
    int unique_neighbor_sum[rows][cols],
    int unique_counts[rows])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_unique = 0;

    for (int r = 0; r < rows; ++r) {
        int count = 0;

        for (int k = 0; k < cols; ++k) {
            unique_vals[r][k] = 0;
            unique_neighbor_sum[r][k] = 0;
        }

        for (int c = 0; c < cols; ++c) {
            int v = matrix[r][c];
            int pos = -1;

            for (int i = 0; i < count; ++i) {
                if (unique_vals[r][i] == v) {
                    pos = i;
                    break;
                }
            }

            if (pos == -1) {
                pos = count;
                unique_vals[r][count] = v;
                unique_neighbor_sum[r][count] = 0;
                ++count;
            }

            int local_sum = matrix[r][c];
            if (r > 0) {
                local_sum += matrix[r - 1][c];
            }
            if (r + 1 < rows) {
                local_sum += matrix[r + 1][c];
            }
            if (c > 0) {
                local_sum += matrix[r][c - 1];
            }
            if (c + 1 < cols) {
                local_sum += matrix[r][c + 1];
            }

            unique_neighbor_sum[r][pos] += local_sum;
        }

        unique_counts[r] = count;
        total_unique += count;
    }

    return total_unique;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int build_row_unique_neighbor_sums(int rows, int cols, const int matrix[rows][cols], int unique_vals[rows][cols], int unique_neighbor_sum[rows][cols], int unique_counts[rows])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_unique = 0;

    for (int r = 0; r < rows; ++r) {
        int count = 0;

        for (int k = 0; k < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - k));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&unique_vals[r][k], vzero, vl);
            __riscv_vse32_v_i32m1((int32_t *)&unique_neighbor_sum[r][k], vzero, vl);
            k += (int)vl;
        }

        int base_sum[cols];
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vlocal = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r][c], vl);

            if (r > 0) {
                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r - 1][c], vl);
                vlocal = __riscv_vadd_vv_i32m1(vlocal, vup, vl);
            }
            if (r + 1 < rows) {
                vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r + 1][c], vl);
                vlocal = __riscv_vadd_vv_i32m1(vlocal, vdown, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)&base_sum[c], vlocal, vl);
            c += (int)vl;
        }

        for (int c = 0; c < cols; ++c) {
            int v = matrix[r][c];
            int pos = -1;

            for (int i = 0; i < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                vint32m1_t vu = __riscv_vle32_v_i32m1((const int32_t *)&unique_vals[r][i], vl);
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vu, v, vl);
                long first = __riscv_vfirst_m_b32(meq, vl);
                if (first >= 0) {
                    pos = i + (int)first;
                    break;
                }
                i += (int)vl;
            }

            if (pos == -1) {
                pos = count;
                unique_vals[r][count] = v;
                unique_neighbor_sum[r][count] = 0;
                ++count;
            }

            int local_sum = base_sum[c];
            if (c > 0) {
                local_sum += matrix[r][c - 1];
            }
            if (c + 1 < cols) {
                local_sum += matrix[r][c + 1];
            }

            unique_neighbor_sum[r][pos] += local_sum;
        }

        unique_counts[r] = count;
        total_unique += count;
    }

    return total_unique;
}
