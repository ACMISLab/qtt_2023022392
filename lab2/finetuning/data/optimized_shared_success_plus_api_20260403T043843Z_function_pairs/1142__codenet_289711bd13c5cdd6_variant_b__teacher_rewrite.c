/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1142
 * Dataset record id: teacher::codenet_289711bd13c5cdd6_variant_b::grounded_direct_v1
 * sample_id: codenet_289711bd13c5cdd6_variant_b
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
void multiscale_neighbor_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int scratch[rows][cols], int max_level)
{
    if (rows <= 0 || cols <= 0 || max_level < 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            dst[r][c] = src[r][c];
            c++;
        }
        r++;
    }

    int stride = 1;
    while (max_level > 0) {
        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int sum = dst[r][c];
                int cnt = 1;
                int rr = r - stride;
                int cc = c - stride;

                if (rr >= 0) {
                    sum += dst[rr][c];
                    cnt++;
                }
                rr = r + stride;
                if (rr < rows) {
                    sum += dst[rr][c];
                    cnt++;
                }
                if (cc >= 0) {
                    sum += dst[r][cc];
                    cnt++;
                }
                cc = c + stride;
                if (cc < cols) {
                    sum += dst[r][cc];
                    cnt++;
                }

                scratch[r][c] = sum / cnt;
                c++;
            }
            r++;
        }

        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                dst[r][c] = scratch[r][c];
                c++;
            }
            r++;
        }

        stride *= 2;
        max_level /= 2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void multiscale_neighbor_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols],
                                    int scratch[rows][cols], int max_level)
{
    if (rows <= 0 || cols <= 0 || max_level < 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(&src[r][c], vl);
            __riscv_vse32_v_i32m1(&dst[r][c], v, vl);
            c += (int)vl;
        }
    }

    int stride = 1;
    while (max_level > 0) {
        for (int r = 0; r < rows; ++r) {
            const int *cur_row = dst[r];
            const int *up_row = (r - stride >= 0) ? dst[r - stride] : (const int *)0;
            const int *down_row = (r + stride < rows) ? dst[r + stride] : (const int *)0;
            int *out_row = scratch[r];

            int base_cnt = 1 + (up_row != 0) + (down_row != 0);

            int t = cols - stride;

            int right_end = (t < stride) ? t : stride;
            if (right_end < 0) {
                right_end = 0;
            }

            int neither_start = t;
            if (neither_start < 0) {
                neither_start = 0;
            }
            if (neither_start > cols) {
                neither_start = cols;
            }

            int neither_end = stride;
            if (neither_end < 0) {
                neither_end = 0;
            }
            if (neither_end > cols) {
                neither_end = cols;
            }
            if (neither_start > neither_end) {
                neither_start = neither_end;
            }

            int both_start = stride;
            if (both_start < 0) {
                both_start = 0;
            }
            if (both_start > cols) {
                both_start = cols;
            }

            int both_end = t;
            if (both_end < 0) {
                both_end = 0;
            }
            if (both_end > cols) {
                both_end = cols;
            }
            if (both_start > both_end) {
                both_start = both_end;
            }

            int left_start = (t > stride) ? t : stride;
            if (left_start < 0) {
                left_start = 0;
            }
            if (left_start > cols) {
                left_start = cols;
            }

            int c = 0;
            const int cnt_right = base_cnt + 1;
            while (c < right_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(right_end - c));
                vint32m1_t vsum = __riscv_vle32_v_i32m1(cur_row + c, vl);
                if (up_row) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1(up_row + c, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                }
                if (down_row) {
                    vint32m1_t vdown = __riscv_vle32_v_i32m1(down_row + c, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                }
                vint32m1_t vright = __riscv_vle32_v_i32m1(cur_row + c + stride, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, cnt_right, vl);
                __riscv_vse32_v_i32m1(out_row + c, vavg, vl);
                c += (int)vl;
            }

            c = neither_start;
            const int cnt_neither = base_cnt;
            while (c < neither_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(neither_end - c));
                vint32m1_t vsum = __riscv_vle32_v_i32m1(cur_row + c, vl);
                if (up_row) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1(up_row + c, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                }
                if (down_row) {
                    vint32m1_t vdown = __riscv_vle32_v_i32m1(down_row + c, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                }
                vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, cnt_neither, vl);
                __riscv_vse32_v_i32m1(out_row + c, vavg, vl);
                c += (int)vl;
            }

            c = both_start;
            const int cnt_both = base_cnt + 2;
            while (c < both_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(both_end - c));
                vint32m1_t vsum = __riscv_vle32_v_i32m1(cur_row + c, vl);
                if (up_row) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1(up_row + c, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                }
                if (down_row) {
                    vint32m1_t vdown = __riscv_vle32_v_i32m1(down_row + c, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                }
                vint32m1_t vleft = __riscv_vle32_v_i32m1(cur_row + c - stride, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(cur_row + c + stride, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, cnt_both, vl);
                __riscv_vse32_v_i32m1(out_row + c, vavg, vl);
                c += (int)vl;
            }

            c = left_start;
            const int cnt_left = base_cnt + 1;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vsum = __riscv_vle32_v_i32m1(cur_row + c, vl);
                if (up_row) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1(up_row + c, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                }
                if (down_row) {
                    vint32m1_t vdown = __riscv_vle32_v_i32m1(down_row + c, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                }
                vint32m1_t vleft = __riscv_vle32_v_i32m1(cur_row + c - stride, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, cnt_left, vl);
                __riscv_vse32_v_i32m1(out_row + c, vavg, vl);
                c += (int)vl;
            }
        }

        for (int r = 0; r < rows; ++r) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1(&scratch[r][c], vl);
                __riscv_vse32_v_i32m1(&dst[r][c], v, vl);
                c += (int)vl;
            }
        }

        stride *= 2;
        max_level /= 2;
    }
}
