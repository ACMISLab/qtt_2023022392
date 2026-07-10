/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2618
 * Dataset record id: teacher::codenet_5f342c0cba8653ce_variant_b::grounded_direct_v1
 * sample_id: codenet_5f342c0cba8653ce_variant_b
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
int blockwise_neighbor_residual(const int *matrix, int rows, int cols, int block_rows, int block_cols, int *residual) {
    if (!matrix || !residual || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    int positive_count = 0;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int cnt = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const int *row_ptr = matrix + rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += row_ptr[cc];
                            cnt += 1;
                        }
                    }

                    int idx = r * cols + c;
                    int local_mean = sum / cnt;
                    residual[idx] = matrix[idx] - local_mean;
                    if (residual[idx] > 0) {
                        positive_count += 1;
                    }
                }
            }
        }
    }

    return positive_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blockwise_neighbor_residual(const int *matrix, int rows, int cols, int block_rows, int block_cols, int *residual)
{
    if (!matrix || !residual || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    int positive_count = 0;

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int cnt = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const int *row_ptr = matrix + rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += row_ptr[cc];
                        cnt += 1;
                    }
                }
                int idx = r * cols + c;
                int local_mean = sum / cnt;
                int v = matrix[idx] - local_mean;
                residual[idx] = v;
                if (v > 0) {
                    positive_count += 1;
                }
            }
        }
        return positive_count;
    }

    for (int c = 0; c < cols; ++c) {
        int r = 0;
        int sum = 0;
        int cnt = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            const int *row_ptr = matrix + rr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum += row_ptr[cc];
                cnt += 1;
            }
        }
        int idx = c;
        int local_mean = sum / cnt;
        int v = matrix[idx] - local_mean;
        residual[idx] = v;
        if (v > 0) {
            positive_count += 1;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int r = rows - 1;
        int sum = 0;
        int cnt = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            const int *row_ptr = matrix + rr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum += row_ptr[cc];
                cnt += 1;
            }
        }
        int idx = r * cols + c;
        int local_mean = sum / cnt;
        int v = matrix[idx] - local_mean;
        residual[idx] = v;
        if (v > 0) {
            positive_count += 1;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int sum = 0;
            int cnt = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = matrix + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                    cnt += 1;
                }
            }
            int idx = r * cols + c;
            int local_mean = sum / cnt;
            int v = matrix[idx] - local_mean;
            residual[idx] = v;
            if (v > 0) {
                positive_count += 1;
            }
        }

        {
            int c = cols - 1;
            int sum = 0;
            int cnt = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = matrix + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                    cnt += 1;
                }
            }
            int idx = r * cols + c;
            int local_mean = sum / cnt;
            int v = matrix[idx] - local_mean;
            residual[idx] = v;
            if (v > 0) {
                positive_count += 1;
            }
        }

        const int *row_m1 = matrix + (r - 1) * cols;
        const int *row_0 = matrix + r * cols;
        const int *row_p1 = matrix + (r + 1) * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c - 1), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c), vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c + 1), vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c), vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c + 1), vl);
            vint32m1_t d0 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c - 1), vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c), vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c + 1), vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(a0, a1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, a2, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, b0, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, b1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, b2, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, d0, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, d1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, d2, vl);

            vint32m1_t meanv = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
            vint32m1_t resv = __riscv_vsub_vv_i32m1(b1, meanv, vl);
            __riscv_vse32_v_i32m1((int32_t *)(residual + r * cols + c), resv, vl);

            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(resv, 0, vl);
            positive_count += (int)__riscv_vcpop_m_b32(m_pos, vl);

            c += (int)vl;
        }
    }

    return positive_count;
}
