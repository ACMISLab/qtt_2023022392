/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7024
 * Dataset record id: teacher::codenet_ad9d4bb8753e8944_variant_b::grounded_direct_v1
 * sample_id: codenet_ad9d4bb8753e8944_variant_b
 * split: val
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
int expand_plateau_frontier(
    int rows,
    int cols,
    const int matrix[rows][cols],
    int frontier[][2],
    int frontier_count,
    int next_frontier[][2],
    int next_capacity,
    unsigned char visited[rows][cols],
    int tolerance,
    long long *neighbor_accum
) {
    if (neighbor_accum) {
        *neighbor_accum = 0;
    }
    if (rows <= 0 || cols <= 0 || frontier_count <= 0 || next_capacity <= 0) {
        return 0;
    }

    int next_count = 0;
    long long accum = 0;

    for (int i = frontier_count - 1; i >= 0; --i) {
        int r = frontier[i][0];
        int c = frontier[i][1];
        if (r < 0 || r >= rows || c < 0 || c >= cols) {
            continue;
        }

        int center = matrix[r][c];

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }

            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (dc == 0 && dr == 0) {
                    continue;
                }
                if (cc < 0 || cc >= cols) {
                    continue;
                }

                long long diff = (long long)matrix[rr][cc] - (long long)center;
                if (diff < 0) {
                    diff = -diff;
                }

                if (diff <= (long long)tolerance) {
                    accum += matrix[rr][cc];
                    if (!visited[rr][cc] && next_count < next_capacity) {
                        visited[rr][cc] = 1;
                        next_frontier[next_count][0] = rr;
                        next_frontier[next_count][1] = cc;
                        ++next_count;
                    }
                }
            }
        }
    }

    if (neighbor_accum) {
        *neighbor_accum = accum;
    }
    return next_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_plateau_frontier(int rows, int cols, const int matrix[rows][cols], int frontier[][2], int frontier_count, int next_frontier[][2], int next_capacity, unsigned char visited[rows][cols], int tolerance, long long *neighbor_accum)
{
    if (neighbor_accum) {
        *neighbor_accum = 0;
    }
    if (rows <= 0 || cols <= 0 || frontier_count <= 0 || next_capacity <= 0) {
        return 0;
    }

    int next_count = 0;
    long long tol64 = (long long)tolerance;

    const size_t vl = __riscv_vsetvl_e64m1(8);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);

    for (int i = frontier_count - 1; i >= 0; --i) {
        int r = frontier[i][0];
        int c = frontier[i][1];
        if (r < 0 || r >= rows || c < 0 || c >= cols) {
            continue;
        }

        int center = matrix[r][c];
        int64_t accepted_vals[16] = {0};
        int accepted_n = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }

            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) {
                    continue;
                }

                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }

                long long diff = (long long)matrix[rr][cc] - (long long)center;
                if (diff < 0) {
                    diff = -diff;
                }

                if (diff <= tol64) {
                    accepted_vals[accepted_n++] = (int64_t)matrix[rr][cc];
                    if (!visited[rr][cc] && next_count < next_capacity) {
                        visited[rr][cc] = 1;
                        next_frontier[next_count][0] = rr;
                        next_frontier[next_count][1] = cc;
                        ++next_count;
                    }
                }
            }
        }

        if (accepted_n) {
            for (int off = 0; off < 8; off += (int)vl) {
                vint64m1_t vvals = __riscv_vle64_v_i64m1(&accepted_vals[off], vl);
                vacc = __riscv_vadd_vv_i64m1(vacc, vvals, vl);
            }
        }
    }

    if (neighbor_accum) {
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vrsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vl);
        long long accum = (long long)__riscv_vmv_x_s_i64m1_i64(vrsum);
        *neighbor_accum = accum;
    }
    return next_count;
}
