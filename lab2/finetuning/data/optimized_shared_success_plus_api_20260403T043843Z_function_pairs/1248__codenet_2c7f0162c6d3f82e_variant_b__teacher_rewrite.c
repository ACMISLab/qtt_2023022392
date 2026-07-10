/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1248
 * Dataset record id: teacher::codenet_2c7f0162c6d3f82e_variant_b::grounded_direct_v1
 * sample_id: codenet_2c7f0162c6d3f82e_variant_b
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
int compact_rows_and_stencil5(int *mat, int rows, int cols, int *tmp)
{
    if (mat == 0 || tmp == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int write_row = 0;
    for (int r = 0; r < rows; ++r) {
        int duplicate = 0;
        if (write_row > 0) {
            duplicate = 1;
            int prev_base = (write_row - 1) * cols;
            int curr_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                if (mat[curr_base + c] != mat[prev_base + c]) {
                    duplicate = 0;
                    break;
                }
            }
        }

        if (!duplicate) {
            if (write_row != r) {
                int dst_base = write_row * cols;
                int src_base = r * cols;
                for (int c = 0; c < cols; ++c) {
                    mat[dst_base + c] = mat[src_base + c];
                }
            }
            ++write_row;
        }
    }

    for (int r = 0; r < write_row; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int sum = mat[base + c];
            int cnt = 1;

            if (r > 0) {
                sum += mat[(r - 1) * cols + c];
                ++cnt;
            }
            if (r + 1 < write_row) {
                sum += mat[(r + 1) * cols + c];
                ++cnt;
            }
            if (c > 0) {
                sum += mat[base + c - 1];
                ++cnt;
            }
            if (c + 1 < cols) {
                sum += mat[base + c + 1];
                ++cnt;
            }

            tmp[base + c] = sum / cnt;
        }
    }

    for (int r = 0; r < write_row; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            mat[base + c] = tmp[base + c];
        }
    }

    return write_row;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_rows_and_stencil5(int *mat, int rows, int cols, int *tmp)
{
    if (mat == 0 || tmp == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int write_row = 0;
    for (int r = 0; r < rows; ++r) {
        int duplicate = 0;
        if (write_row > 0) {
            duplicate = 1;
            int prev_base = (write_row - 1) * cols;
            int curr_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                if (mat[curr_base + c] != mat[prev_base + c]) {
                    duplicate = 0;
                    break;
                }
            }
        }

        if (!duplicate) {
            if (write_row != r) {
                int dst_base = write_row * cols;
                int src_base = r * cols;
                int offset = 0;
                int remaining = cols;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(mat + src_base + offset), vl);
                    __riscv_vse32_v_i32m1((int32_t *)(mat + dst_base + offset), v, vl);
                    offset += (int)vl;
                    remaining -= (int)vl;
                }
            }
            ++write_row;
        }
    }

    for (int r = 0; r < write_row; ++r) {
        int base = r * cols;

        {
            int sum = mat[base];
            int cnt = 1;
            if (r > 0) {
                sum += mat[(r - 1) * cols];
                ++cnt;
            }
            if (r + 1 < write_row) {
                sum += mat[(r + 1) * cols];
                ++cnt;
            }
            if (cols > 1) {
                sum += mat[base + 1];
                ++cnt;
            }
            tmp[base] = sum / cnt;
        }

        if (cols > 2) {
            if (r > 0 && r + 1 < write_row) {
                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                    vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)(mat + base + c), vl);
                    vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)(mat + (r - 1) * cols + c), vl);
                    vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)(mat + (r + 1) * cols + c), vl);
                    vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)(mat + base + c - 1), vl);
                    vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)(mat + base + c + 1), vl);

                    vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, v_up, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

                    vint32m1_t v_avg = __riscv_vdiv_vx_i32m1(v_sum, 5, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(tmp + base + c), v_avg, vl);
                    c += (int)vl;
                }
            } else {
                for (int c = 1; c < cols - 1; ++c) {
                    int sum = mat[base + c];
                    int cnt = 1;
                    if (r > 0) {
                        sum += mat[(r - 1) * cols + c];
                        ++cnt;
                    }
                    if (r + 1 < write_row) {
                        sum += mat[(r + 1) * cols + c];
                        ++cnt;
                    }
                    sum += mat[base + c - 1];
                    ++cnt;
                    sum += mat[base + c + 1];
                    ++cnt;
                    tmp[base + c] = sum / cnt;
                }
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int sum = mat[base + c];
            int cnt = 1;
            if (r > 0) {
                sum += mat[(r - 1) * cols + c];
                ++cnt;
            }
            if (r + 1 < write_row) {
                sum += mat[(r + 1) * cols + c];
                ++cnt;
            }
            sum += mat[base + c - 1];
            ++cnt;
            tmp[base + c] = sum / cnt;
        }
    }

    for (int r = 0; r < write_row; ++r) {
        int base = r * cols;
        int offset = 0;
        int remaining = cols;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmp + base + offset), vl);
            __riscv_vse32_v_i32m1((int32_t *)(mat + base + offset), v, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    }

    return write_row;
}
