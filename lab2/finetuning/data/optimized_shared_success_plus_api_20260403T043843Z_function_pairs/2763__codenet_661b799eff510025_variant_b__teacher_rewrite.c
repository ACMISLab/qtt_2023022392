/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2763
 * Dataset record id: teacher::codenet_661b799eff510025_variant_b::grounded_direct_v1
 * sample_id: codenet_661b799eff510025_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int count_prefix_dominant_edges(const int *matrix, int rows, int cols) {
    if (matrix == 0 || rows <= 0 || cols <= 1) {
        return 0;
    }

    int result = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * cols;
        long long row_total = 0;

        for (int c = 0; c < cols; ++c) {
            row_total += row_ptr[c];
        }

        long long prefix = 0;
        for (int c = 0; c < cols - 1; ++c) {
            prefix += row_ptr[c];
            if (prefix >= row_total - prefix) {
                long long neighbor_sum = 0;
                int neighbor_count = 0;

                if (r > 0) {
                    const int *up = matrix + (r - 1) * cols;
                    neighbor_sum += up[c] + up[c + 1];
                    neighbor_count += 2;
                }
                if (r + 1 < rows) {
                    const int *down = matrix + (r + 1) * cols;
                    neighbor_sum += down[c] + down[c + 1];
                    neighbor_count += 2;
                }

                if (neighbor_count == 0 || (long long)row_ptr[c] * neighbor_count >= neighbor_sum) {
                    result += 1;
                }
            }
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_prefix_dominant_edges(const int *matrix, int rows, int cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 1) {
        return 0;
    }

    int result = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * cols;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
            vint64m2_t vw = __riscv_vwadd_vx_i64m2(v, 0, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, vw, vl);
            c += (int)vl;
        }
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vtotal = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
        long long row_total = (long long)__riscv_vmv_x_s_i64m1_i64(vtotal);

        const int has_up = (r > 0);
        const int has_down = (r + 1 < rows);
        const int neighbor_count = (has_up ? 2 : 0) + (has_down ? 2 : 0);
        const int *up = has_up ? (matrix + (r - 1) * cols) : 0;
        const int *down = has_down ? (matrix + (r + 1) * cols) : 0;

        long long prefix = 0;
        for (int c = 0; c < cols - 1; ++c) {
            int cur = row_ptr[c];
            prefix += (long long)cur;
            if (prefix >= row_total - prefix) {
                long long neighbor_sum = 0;
                if (has_up) {
                    neighbor_sum += (long long)up[c] + (long long)up[c + 1];
                }
                if (has_down) {
                    neighbor_sum += (long long)down[c] + (long long)down[c + 1];
                }
                if (neighbor_count == 0 || (long long)cur * (long long)neighbor_count >= neighbor_sum) {
                    result += 1;
                }
            }
        }
    }

    return result;
}
