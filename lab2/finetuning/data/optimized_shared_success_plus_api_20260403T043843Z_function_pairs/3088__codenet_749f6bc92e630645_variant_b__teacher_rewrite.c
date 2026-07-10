/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3088
 * Dataset record id: teacher::codenet_749f6bc92e630645_variant_b::grounded_direct_v1
 * sample_id: codenet_749f6bc92e630645_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void rebuild_and_blur_rows(const int *ops, int rows, int cols, int erase_token, int *cleaned, int *blurred)
{
    if (!ops || !cleaned || !blurred || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *op_row = ops + r * cols;
        int *clean_row = cleaned + r * cols;
        int write = 0;

        for (int c = 0; c < cols; ++c) {
            int v = op_row[c];
            if (v == erase_token) {
                if (write > 0) {
                    --write;
                }
            } else if (write < cols) {
                clean_row[write] = v;
                ++write;
            }
        }

        while (write < cols) {
            clean_row[write] = 0;
            ++write;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum += cleaned[nr * cols + nc];
                    ++count;
                }
            }

            blurred[r * cols + c] = (count > 0) ? (sum / count) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rebuild_and_blur_rows(const int *ops, int rows, int cols, int erase_token, int *cleaned, int *blurred)
{
    if (!ops || !cleaned || !blurred || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *op_row = ops + r * cols;
        int *clean_row = cleaned + r * cols;
        int write = 0;

        for (int c = 0; c < cols; ++c) {
            int v = op_row[c];
            if (v == erase_token) {
                if (write > 0) {
                    --write;
                }
            } else if (write < cols) {
                clean_row[write] = v;
                ++write;
            }
        }

        while (write < cols) {
            clean_row[write] = 0;
            ++write;
        }
    }

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int count = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        sum += cleaned[nr * cols + nc];
                        ++count;
                    }
                }
                blurred[r * cols + c] = (count > 0) ? (sum / count) : 0;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int count = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        sum += cleaned[nr * cols + nc];
                        ++count;
                    }
                }
                blurred[r * cols + c] = (count > 0) ? (sum / count) : 0;
            }
            continue;
        }

        {
            int c = 0;
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum += cleaned[nr * cols + nc];
                    ++count;
                }
            }
            blurred[r * cols + c] = (count > 0) ? (sum / count) : 0;
        }

        const int *row_up = cleaned + (r - 1) * cols;
        const int *row_mid = cleaned + r * cols;
        const int *row_dn = cleaned + (r + 1) * cols;
        int *out_row = blurred + r * cols;

        int c = 1;
        int remaining = cols - 2;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t u_l = __riscv_vle32_v_i32m1(row_up + c - 1, vl);
            vint32m1_t u_m = __riscv_vle32_v_i32m1(row_up + c, vl);
            vint32m1_t u_r = __riscv_vle32_v_i32m1(row_up + c + 1, vl);

            vint32m1_t m_l = __riscv_vle32_v_i32m1(row_mid + c - 1, vl);
            vint32m1_t m_m = __riscv_vle32_v_i32m1(row_mid + c, vl);
            vint32m1_t m_r = __riscv_vle32_v_i32m1(row_mid + c + 1, vl);

            vint32m1_t d_l = __riscv_vle32_v_i32m1(row_dn + c - 1, vl);
            vint32m1_t d_m = __riscv_vle32_v_i32m1(row_dn + c, vl);
            vint32m1_t d_r = __riscv_vle32_v_i32m1(row_dn + c + 1, vl);

            vint32m1_t sum0 = __riscv_vadd_vv_i32m1(u_l, u_m, vl);
            sum0 = __riscv_vadd_vv_i32m1(sum0, u_r, vl);
            sum0 = __riscv_vadd_vv_i32m1(sum0, m_l, vl);
            sum0 = __riscv_vadd_vv_i32m1(sum0, m_m, vl);
            sum0 = __riscv_vadd_vv_i32m1(sum0, m_r, vl);
            sum0 = __riscv_vadd_vv_i32m1(sum0, d_l, vl);
            sum0 = __riscv_vadd_vv_i32m1(sum0, d_m, vl);
            sum0 = __riscv_vadd_vv_i32m1(sum0, d_r, vl);

            vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum0, 9, vl);
            __riscv_vse32_v_i32m1(out_row + c, avg, vl);

            c += (int)vl;
            remaining -= (int)vl;
        }

        {
            int cc = cols - 1;
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = cc + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum += cleaned[nr * cols + nc];
                    ++count;
                }
            }
            blurred[r * cols + cc] = (count > 0) ? (sum / count) : 0;
        }
    }
}
