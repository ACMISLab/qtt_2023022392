/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5207
 * Dataset record id: teacher::codenet_ce3ca0cd1974ee30_variant_b::grounded_direct_v1
 * sample_id: codenet_ce3ca0cd1974ee30_variant_b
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
int split_mid_block_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    int slow = 0;
    int fast = 0;
    while (fast < rows) {
        slow += 1;
        fast += 2;
    }
    int mid = slow - 1;

    int r = 0;
    while (r <= mid) {
        int c = 0;
        while (c < cols) {
            int acc = src[r][c] * 2;
            if (r > 0) {
                acc += src[r - 1][c];
            }
            if (r + 1 < rows) {
                acc += src[r + 1][c];
            }
            if (c > 0) {
                acc += src[r][c - 1];
            }
            if (c + 1 < cols) {
                acc += src[r][c + 1];
            }
            dst[r][c] = acc;
            c += 1;
        }
        r += 1;
    }

    int br = mid + 1;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + 2;
            int c_end = bc + 2;
            if (r_end > rows) {
                r_end = rows;
            }
            if (c_end > cols) {
                c_end = cols;
            }

            int block_sum = 0;
            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    block_sum += src[r][c];
                    c += 1;
                }
                r += 1;
            }

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int acc = src[r][c] + block_sum;
                    if (r > 0) {
                        acc += src[r - 1][c];
                    }
                    if (c > 0) {
                        acc += src[r][c - 1];
                    }
                    dst[r][c] = acc;
                    c += 1;
                }
                r += 1;
            }

            bc += 2;
        }
        br += 2;
    }

    return mid;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int split_mid_block_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    int slow = 0;
    int fast = 0;
    while (fast < rows) {
        slow += 1;
        fast += 2;
    }
    int mid = slow - 1;

    int r = 0;
    while (r <= mid) {
        const int *row = &src[r][0];
        const int *row_up = (r > 0) ? &src[r - 1][0] : (const int *)0;
        const int *row_down = (r + 1 < rows) ? &src[r + 1][0] : (const int *)0;
        int *out = &dst[r][0];

        if (cols == 1) {
            int acc = row[0] * 2;
            if (row_up) {
                acc += row_up[0];
            }
            if (row_down) {
                acc += row_down[0];
            }
            out[0] = acc;
            r += 1;
            continue;
        }

        int acc0 = row[0] * 2;
        if (row_up) {
            acc0 += row_up[0];
        }
        if (row_down) {
            acc0 += row_down[0];
        }
        acc0 += row[1];
        out[0] = acc0;

        int c = 1;
        if (row_up && row_down) {
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t v_center = __riscv_vle32_v_i32m1(row + c, vl);
                vint32m1_t v_acc = __riscv_vadd_vv_i32m1(v_center, v_center, vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row_up + c, vl), vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row_down + c, vl), vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row + c - 1, vl), vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row + c + 1, vl), vl);

                __riscv_vse32_v_i32m1(out + c, v_acc, vl);
                c += (int)vl;
            }
        } else if (row_up) {
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t v_center = __riscv_vle32_v_i32m1(row + c, vl);
                vint32m1_t v_acc = __riscv_vadd_vv_i32m1(v_center, v_center, vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row_up + c, vl), vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row + c - 1, vl), vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row + c + 1, vl), vl);

                __riscv_vse32_v_i32m1(out + c, v_acc, vl);
                c += (int)vl;
            }
        } else if (row_down) {
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t v_center = __riscv_vle32_v_i32m1(row + c, vl);
                vint32m1_t v_acc = __riscv_vadd_vv_i32m1(v_center, v_center, vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row_down + c, vl), vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row + c - 1, vl), vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row + c + 1, vl), vl);

                __riscv_vse32_v_i32m1(out + c, v_acc, vl);
                c += (int)vl;
            }
        } else {
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t v_center = __riscv_vle32_v_i32m1(row + c, vl);
                vint32m1_t v_acc = __riscv_vadd_vv_i32m1(v_center, v_center, vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row + c - 1, vl), vl);
                v_acc = __riscv_vadd_vv_i32m1(v_acc, __riscv_vle32_v_i32m1(row + c + 1, vl), vl);

                __riscv_vse32_v_i32m1(out + c, v_acc, vl);
                c += (int)vl;
            }
        }

        int last = cols - 1;
        int accl = row[last] * 2;
        if (row_up) {
            accl += row_up[last];
        }
        if (row_down) {
            accl += row_down[last];
        }
        accl += row[last - 1];
        out[last] = accl;

        r += 1;
    }

    int br = mid + 1;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + 2;
            int c_end = bc + 2;
            if (r_end > rows) {
                r_end = rows;
            }
            if (c_end > cols) {
                c_end = cols;
            }

            int block_sum = 0;
            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    block_sum += src[r][c];
                    c += 1;
                }
                r += 1;
            }

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int acc = src[r][c] + block_sum;
                    if (r > 0) {
                        acc += src[r - 1][c];
                    }
                    if (c > 0) {
                        acc += src[r][c - 1];
                    }
                    dst[r][c] = acc;
                    c += 1;
                }
                r += 1;
            }

            bc += 2;
        }
        br += 2;
    }

    return mid;
}
