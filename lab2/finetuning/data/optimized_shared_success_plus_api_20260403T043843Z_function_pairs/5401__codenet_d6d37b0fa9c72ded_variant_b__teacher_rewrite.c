/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5401
 * Dataset record id: teacher::codenet_d6d37b0fa9c72ded_variant_b::grounded_direct_v1
 * sample_id: codenet_d6d37b0fa9c72ded_variant_b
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
void matrix_partition_block_stencil(const int *src, int *row_partitioned, int *out, int rows, int cols, int pivot)
{
    if (!src || !row_partitioned || !out || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int base = r * cols;
        const int *in_row = src + base;
        int *part_row = row_partitioned + base;
        int left = 0;
        int right = cols - 1;
        int write_left = 0;
        int write_right = cols - 1;

        while (left <= right) {
            while (left <= right && in_row[left] <= pivot) {
                part_row[write_left] = in_row[left];
                write_left++;
                left++;
            }
            while (left <= right && in_row[right] >= pivot) {
                part_row[write_right] = in_row[right];
                write_right--;
                right--;
            }
            if (left <= right) {
                part_row[write_left] = in_row[right];
                write_left++;
                part_row[write_right] = in_row[left];
                write_right--;
                left++;
                right--;
            }
        }
        r++;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        while (bc < cols) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            int rr = br;
            while (rr < r_end) {
                int cc = bc;
                while (cc < c_end) {
                    int sum = 0;
                    int nr = rr - 1;

                    while (nr <= rr + 1) {
                        if (nr >= 0 && nr < rows) {
                            int nc = cc - 1;
                            while (nc <= cc + 1) {
                                if (nc >= 0 && nc < cols) {
                                    int v = row_partitioned[nr * cols + nc];
                                    if (nr == rr && nc == cc) {
                                        sum += v * 2;
                                    } else {
                                        sum += v;
                                    }
                                }
                                nc++;
                            }
                        }
                        nr++;
                    }

                    out[rr * cols + cc] = sum;
                    cc++;
                }
                rr++;
            }

            bc += 4;
        }

        br += 2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_partition_block_stencil(const int *src, int *row_partitioned, int *out, int rows, int cols, int pivot)
{
    if (!src || !row_partitioned || !out || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int base = r * cols;
        const int *in_row = src + base;
        int *part_row = row_partitioned + base;
        int left = 0;
        int right = cols - 1;
        int write_left = 0;
        int write_right = cols - 1;

        while (left <= right) {
            while (left <= right && in_row[left] <= pivot) {
                part_row[write_left] = in_row[left];
                write_left++;
                left++;
            }
            while (left <= right && in_row[right] >= pivot) {
                part_row[write_right] = in_row[right];
                write_right--;
                right--;
            }
            if (left <= right) {
                part_row[write_left] = in_row[right];
                write_left++;
                part_row[write_right] = in_row[left];
                write_right--;
                left++;
                right--;
            }
        }
        r++;
    }

    int cols_minus1 = cols - 1;

    int rr = 0;
    while (rr < rows) {
        if (rr == 0 || rr == rows - 1 || cols <= 2) {
            int cc = 0;
            while (cc < cols) {
                int sum = 0;
                int nr = rr - 1;
                while (nr <= rr + 1) {
                    if (nr >= 0 && nr < rows) {
                        int nc = cc - 1;
                        while (nc <= cc + 1) {
                            if (nc >= 0 && nc < cols) {
                                int v = row_partitioned[nr * cols + nc];
                                if (nr == rr && nc == cc) {
                                    sum += v * 2;
                                } else {
                                    sum += v;
                                }
                            }
                            nc++;
                        }
                    }
                    nr++;
                }
                out[rr * cols + cc] = sum;
                cc++;
            }
            rr++;
            continue;
        }

        {
            int cc = 0;
            int sum = 0;
            int nr = rr - 1;
            while (nr <= rr + 1) {
                if (nr >= 0 && nr < rows) {
                    int nc = cc - 1;
                    while (nc <= cc + 1) {
                        if (nc >= 0 && nc < cols) {
                            int v = row_partitioned[nr * cols + nc];
                            if (nr == rr && nc == cc) {
                                sum += v * 2;
                            } else {
                                sum += v;
                            }
                        }
                        nc++;
                    }
                }
                nr++;
            }
            out[rr * cols + cc] = sum;
        }

        int cc = 1;
        int interior_limit = cols_minus1;
        while (cc < interior_limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_limit - cc));

            const int *top = row_partitioned + (rr - 1) * cols + cc;
            const int *mid = row_partitioned + rr * cols + cc;
            const int *bot = row_partitioned + (rr + 1) * cols + cc;

            vint32m1_t top_l = __riscv_vle32_v_i32m1(top - 1, vl);
            vint32m1_t top_m = __riscv_vle32_v_i32m1(top, vl);
            vint32m1_t top_r = __riscv_vle32_v_i32m1(top + 1, vl);

            vint32m1_t mid_l = __riscv_vle32_v_i32m1(mid - 1, vl);
            vint32m1_t mid_m = __riscv_vle32_v_i32m1(mid, vl);
            vint32m1_t mid_r = __riscv_vle32_v_i32m1(mid + 1, vl);

            vint32m1_t bot_l = __riscv_vle32_v_i32m1(bot - 1, vl);
            vint32m1_t bot_m = __riscv_vle32_v_i32m1(bot, vl);
            vint32m1_t bot_r = __riscv_vle32_v_i32m1(bot + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(top_l, top_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, top_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, bot_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, bot_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, bot_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_m, vl);

            __riscv_vse32_v_i32m1(out + rr * cols + cc, sum, vl);
            cc += (int)vl;
        }

        {
            int cc_right = cols_minus1;
            int sum = 0;
            int nr = rr - 1;
            while (nr <= rr + 1) {
                if (nr >= 0 && nr < rows) {
                    int nc = cc_right - 1;
                    while (nc <= cc_right + 1) {
                        if (nc >= 0 && nc < cols) {
                            int v = row_partitioned[nr * cols + nc];
                            if (nr == rr && nc == cc_right) {
                                sum += v * 2;
                            } else {
                                sum += v;
                            }
                        }
                        nc++;
                    }
                }
                nr++;
            }
            out[rr * cols + cc_right] = sum;
        }

        rr++;
    }
}
