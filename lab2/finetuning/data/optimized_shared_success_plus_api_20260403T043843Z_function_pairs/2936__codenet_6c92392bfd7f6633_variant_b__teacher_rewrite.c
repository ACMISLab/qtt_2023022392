/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2936
 * Dataset record id: teacher::codenet_6c92392bfd7f6633_variant_b::grounded_direct_v1
 * sample_id: codenet_6c92392bfd7f6633_variant_b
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
int parse_and_neighbor_average(const char *post, int rows, int cols, int grid[rows][cols]) {
    int i = 0;
    int r = 0;

    if (post == 0 || grid == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int number = 0;

            while (post[i] != '\0' && (post[i] < '0' || post[i] > '9')) {
                i++;
            }
            if (post[i] == '\0') {
                return -2;
            }

            do {
                number = number * 10 + (post[i] - '0');
                i++;
            } while (post[i] >= '0' && post[i] <= '9');

            grid[r][c] = number;
            c++;
        }
        r++;
    }

    int smoothed[rows][cols];
    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int count = 0;
            int rr = r - 1;

            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        sum += grid[rr][cc];
                        count++;
                    }
                    cc++;
                }
                rr++;
            }

            smoothed[r][c] = sum / count;
            c++;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            grid[r][c] = smoothed[r][c];
            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_and_neighbor_average(const char *post, int rows, int cols, int grid[rows][cols])
{
    int i = 0;
    int r = 0;

    if (post == 0 || grid == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int number = 0;

            while (post[i] != '\0' && (post[i] < '0' || post[i] > '9')) {
                i++;
            }
            if (post[i] == '\0') {
                return -2;
            }

            do {
                number = number * 10 + (post[i] - '0');
                i++;
            } while (post[i] >= '0' && post[i] <= '9');

            grid[r][c] = number;
            c++;
        }
        r++;
    }

    int smoothed[rows][cols];

    r = 0;
    while (r < rows) {
        if (r > 0 && r < rows - 1 && cols > 2) {
            int c = 1;
            int interior_end = cols - 1;

            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                vint32m1_t top_l = __riscv_vle32_v_i32m1((const int32_t *)&grid[r - 1][c - 1], vl);
                vint32m1_t top_c = __riscv_vle32_v_i32m1((const int32_t *)&grid[r - 1][c], vl);
                vint32m1_t top_r = __riscv_vle32_v_i32m1((const int32_t *)&grid[r - 1][c + 1], vl);

                vint32m1_t mid_l = __riscv_vle32_v_i32m1((const int32_t *)&grid[r][c - 1], vl);
                vint32m1_t mid_c = __riscv_vle32_v_i32m1((const int32_t *)&grid[r][c], vl);
                vint32m1_t mid_r = __riscv_vle32_v_i32m1((const int32_t *)&grid[r][c + 1], vl);

                vint32m1_t bot_l = __riscv_vle32_v_i32m1((const int32_t *)&grid[r + 1][c - 1], vl);
                vint32m1_t bot_c = __riscv_vle32_v_i32m1((const int32_t *)&grid[r + 1][c], vl);
                vint32m1_t bot_r = __riscv_vle32_v_i32m1((const int32_t *)&grid[r + 1][c + 1], vl);

                vint32m1_t sum_top = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(top_l, top_c, vl), top_r, vl);
                vint32m1_t sum_mid = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(mid_l, mid_c, vl), mid_r, vl);
                vint32m1_t sum_bot = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(bot_l, bot_c, vl), bot_r, vl);

                vint32m1_t sum_all = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(sum_top, sum_mid, vl), sum_bot, vl);
                vint32m1_t vavg = __riscv_vdiv_vx_i32m1(sum_all, 9, vl);
                __riscv_vse32_v_i32m1((int32_t *)&smoothed[r][c], vavg, vl);

                c += (int)vl;
            }

            {
                int bc = 0;
                while (bc < cols) {
                    if (bc == 0 || bc == cols - 1) {
                        int sum = 0;
                        int count = 0;
                        int rr = r - 1;

                        while (rr <= r + 1) {
                            int cc = bc - 1;
                            while (cc <= bc + 1) {
                                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                    sum += grid[rr][cc];
                                    count++;
                                }
                                cc++;
                            }
                            rr++;
                        }

                        smoothed[r][bc] = sum / count;
                    }
                    bc++;
                }
            }
        } else {
            int c = 0;
            while (c < cols) {
                int sum = 0;
                int count = 0;
                int rr = r - 1;

                while (rr <= r + 1) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += grid[rr][cc];
                            count++;
                        }
                        cc++;
                    }
                    rr++;
                }

                smoothed[r][c] = sum / count;
                c++;
            }
        }

        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&smoothed[r][c], vl);
            __riscv_vse32_v_i32m1((int32_t *)&grid[r][c], v, vl);
            c += (int)vl;
        }
        r++;
    }

    return 0;
}
