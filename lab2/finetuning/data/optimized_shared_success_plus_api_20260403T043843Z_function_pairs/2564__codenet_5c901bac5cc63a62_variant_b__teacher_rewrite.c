/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2564
 * Dataset record id: teacher::codenet_5c901bac5cc63a62_variant_b::grounded_direct_v1
 * sample_id: codenet_5c901bac5cc63a62_variant_b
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
int find_max_neighborhood_center(const int *matrix, int rows, int cols, int radius)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    int best_r = 0;
    int best_c = 0;
    long long best_sum = 0;
    int initialized = 0;

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) {
            r0 = 0;
        }
        if (r1 >= rows) {
            r1 = rows - 1;
        }

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }

            long long sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = matrix + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += row_ptr[cc];
                }
            }

            if (!initialized || sum > best_sum) {
                best_sum = sum;
                best_r = r;
                best_c = c;
                initialized = 1;
            }
        }
    }

    return best_r * cols + best_c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_max_neighborhood_center(const int *matrix, int rows, int cols, int radius)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    int best_r = 0;
    int best_c = 0;
    long best_sum = 0;
    int initialized = 0;

    long *col_sum = (long *)malloc((size_t)cols * sizeof(long));
    long *prefix = (long *)malloc(((size_t)cols + 1) * sizeof(long));
    if (!col_sum || !prefix) {
        free(col_sum);
        free(prefix);
        for (int r = 0; r < rows; ++r) {
            int r0 = r - radius;
            int r1 = r + radius;
            if (r0 < 0) {
                r0 = 0;
            }
            if (r1 >= rows) {
                r1 = rows - 1;
            }

            for (int c = 0; c < cols; ++c) {
                int c0 = c - radius;
                int c1 = c + radius;
                if (c0 < 0) {
                    c0 = 0;
                }
                if (c1 >= cols) {
                    c1 = cols - 1;
                }

                long sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    const int *row_ptr = matrix + rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += (long)row_ptr[cc];
                    }
                }

                if (!initialized || sum > best_sum) {
                    best_sum = sum;
                    best_r = r;
                    best_c = c;
                    initialized = 1;
                }
            }
        }
        return best_r * cols + best_c;
    }

    for (int c = 0; c < cols; ++c) {
        col_sum[c] = 0;
    }

    int init_r1 = radius;
    if (init_r1 >= rows) {
        init_r1 = rows - 1;
    }
    for (int rr = 0; rr <= init_r1; ++rr) {
        const int *row_ptr = matrix + rr * cols;
        for (int c = 0; c < cols; ++c) {
            col_sum[c] += (long)row_ptr[c];
        }
    }

    const int interior_len = cols - 2 * radius;
    for (int r = 0; r < rows; ++r) {
        if (r > 0) {
            int enter = r + radius;
            if (enter < rows) {
                const int *row_ptr = matrix + enter * cols;
                for (int c = 0; c < cols; ++c) {
                    col_sum[c] += (long)row_ptr[c];
                }
            }

            int leave = r - radius - 1;
            if (leave >= 0) {
                const int *row_ptr = matrix + leave * cols;
                for (int c = 0; c < cols; ++c) {
                    col_sum[c] -= (long)row_ptr[c];
                }
            }
        }

        prefix[0] = 0;
        for (int c = 0; c < cols; ++c) {
            prefix[c + 1] = prefix[c] + col_sum[c];
        }

        long row_best_sum = 0;
        int row_best_c = 0;
        int row_initialized = 0;

        if (interior_len <= 0) {
            for (int c = 0; c < cols; ++c) {
                int c0 = c - radius;
                int c1 = c + radius;
                if (c0 < 0) {
                    c0 = 0;
                }
                if (c1 >= cols) {
                    c1 = cols - 1;
                }
                long sum = prefix[c1 + 1] - prefix[c0];
                if (!row_initialized || sum > row_best_sum) {
                    row_best_sum = sum;
                    row_best_c = c;
                    row_initialized = 1;
                }
            }
        } else {
            for (int c = 0; c < radius; ++c) {
                int c1 = c + radius;
                if (c1 >= cols) {
                    c1 = cols - 1;
                }
                long sum = prefix[c1 + 1];
                if (!row_initialized || sum > row_best_sum) {
                    row_best_sum = sum;
                    row_best_c = c;
                    row_initialized = 1;
                }
            }

            const int interior_start = radius;
            const int interior_end = cols - radius;
            const int len = interior_end - interior_start;
            size_t vlmax = __riscv_vsetvl_e64m1((size_t)len);
            if (vlmax > 0) {
                const int full_len = (int)(((size_t)len / vlmax) * vlmax);

                const vuint64m1_t v_lane = __riscv_vid_v_u64m1(vlmax);
                vint64m1_t vmax = __riscv_vmv_v_x_i64m1(LONG_MIN, vlmax);
                vuint64m1_t vbest_c = __riscv_vmv_v_x_u64m1(ULONG_MAX, vlmax);

                for (int off = 0; off < full_len; off += (int)vlmax) {
                    const int c = interior_start + off;
                    const long *p_hi = prefix + (c + radius + 1);
                    const long *p_lo = prefix + (c - radius);
                    vint64m1_t v_hi = __riscv_vle64_v_i64m1(p_hi, vlmax);
                    vint64m1_t v_lo = __riscv_vle64_v_i64m1(p_lo, vlmax);
                    vint64m1_t v_sum = __riscv_vsub_vv_i64m1(v_hi, v_lo, vlmax);
                    vbool64_t m_gt = __riscv_vmsgt_vv_i64m1_b64(v_sum, vmax, vlmax);
                    vmax = __riscv_vmerge_vvm_i64m1(vmax, v_sum, m_gt, vlmax);
                    vuint64m1_t v_idx = __riscv_vadd_vx_u64m1(v_lane, (unsigned long)c, vlmax);
                    vbest_c = __riscv_vmerge_vvm_u64m1(vbest_c, v_idx, m_gt, vlmax);
                }

                vint64m1_t v_init = __riscv_vmv_v_x_i64m1(LONG_MIN, vlmax);
                vint64m1_t v_redmax = __riscv_vredmax_vs_i64m1_i64m1(vmax, v_init, vlmax);
                long interior_max = __riscv_vmv_x_s_i64m1_i64(v_redmax);

                vbool64_t m_eq = __riscv_vmseq_vx_i64m1_b64(vmax, interior_max, vlmax);
                vuint64m1_t v_inf = __riscv_vmv_v_x_u64m1(ULONG_MAX, vlmax);
                vuint64m1_t v_idx_masked = __riscv_vmerge_vvm_u64m1(v_inf, vbest_c, m_eq, vlmax);
                vuint64m1_t v_initmin = __riscv_vmv_v_x_u64m1(ULONG_MAX, vlmax);
                vuint64m1_t v_redmin = __riscv_vredminu_vs_u64m1_u64m1(v_idx_masked, v_initmin, vlmax);
                unsigned long interior_best_col = __riscv_vmv_x_s_u64m1_u64(v_redmin);

                if (!row_initialized || interior_max > row_best_sum) {
                    row_best_sum = interior_max;
                    row_best_c = (int)interior_best_col;
                    row_initialized = 1;
                }

                for (int c = interior_start + full_len; c < interior_end; ++c) {
                    long sum = prefix[c + radius + 1] - prefix[c - radius];
                    if (sum > row_best_sum) {
                        row_best_sum = sum;
                        row_best_c = c;
                    }
                }
            } else {
                for (int c = interior_start; c < interior_end; ++c) {
                    long sum = prefix[c + radius + 1] - prefix[c - radius];
                    if (!row_initialized || sum > row_best_sum) {
                        row_best_sum = sum;
                        row_best_c = c;
                        row_initialized = 1;
                    }
                }
            }

            for (int c = cols - radius; c < cols; ++c) {
                int c0 = c - radius;
                if (c0 < 0) {
                    c0 = 0;
                }
                long sum = prefix[cols] - prefix[c0];
                if (sum > row_best_sum) {
                    row_best_sum = sum;
                    row_best_c = c;
                }
            }
        }

        if (!initialized || row_best_sum > best_sum) {
            best_sum = row_best_sum;
            best_r = r;
            best_c = row_best_c;
            initialized = 1;
        }
    }

    free(col_sum);
    free(prefix);

    return best_r * cols + best_c;
}
