/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1540
 * Dataset record id: teacher::codenet_371ce03e144f8faf_variant_b::grounded_direct_v1
 * sample_id: codenet_371ce03e144f8faf_variant_b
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
void accumulate_neighborhood_digit_sums(int rows, int cols, const int in[rows][cols], int out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int sum = 0;
            int rr = r0;
            while (rr <= r1) {
                int cc = c0;
                while (cc <= c1) {
                    long long v = (long long)in[rr][cc];
                    if (v < 0) {
                        v = -v;
                    }
                    while (v != 0) {
                        sum += (int)(v % 10);
                        v /= 10;
                    }
                    cc++;
                }
                rr++;
            }

            out[r][c] = sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_neighborhood_digit_sums(int rows, int cols, const int in[rows][cols], int out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int32_t d_prev_buf[cols];
    int32_t d_cur_buf[cols];
    int32_t d_next_buf[cols];
    int32_t vert_buf[cols];

    int32_t *d_prev = d_prev_buf;
    int32_t *d_cur = d_cur_buf;
    int32_t *d_next = d_next_buf;
    int32_t *vert = vert_buf;

    for (int c = 0; c < cols; ++c) {
        long long v = (long long)in[0][c];
        if (v < 0) v = -v;
        int s = 0;
        while (v != 0) {
            s += (int)(v % 10);
            v /= 10;
        }
        d_cur[c] = (int32_t)s;
    }

    if (rows > 1) {
        for (int c = 0; c < cols; ++c) {
            long long v = (long long)in[1][c];
            if (v < 0) v = -v;
            int s = 0;
            while (v != 0) {
                s += (int)(v % 10);
                v /= 10;
            }
            d_next[c] = (int32_t)s;
        }
    }

    for (int r = 0; r < rows; ++r) {
        size_t c = 0;
        while (c < (size_t)cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)cols - c);

            vint32m1_t vs = __riscv_vle32_v_i32m1(d_cur + c, vl);

            if (rows == 1) {
            } else if (r == 0) {
                vint32m1_t vnext = __riscv_vle32_v_i32m1(d_next + c, vl);
                vs = __riscv_vadd_vv_i32m1(vs, vnext, vl);
            } else if (r == rows - 1) {
                vint32m1_t vprev = __riscv_vle32_v_i32m1(d_prev + c, vl);
                vs = __riscv_vadd_vv_i32m1(vprev, vs, vl);
            } else {
                vint32m1_t vprev = __riscv_vle32_v_i32m1(d_prev + c, vl);
                vint32m1_t vnext = __riscv_vle32_v_i32m1(d_next + c, vl);
                vs = __riscv_vadd_vv_i32m1(vprev, vs, vl);
                vs = __riscv_vadd_vv_i32m1(vs, vnext, vl);
            }

            __riscv_vse32_v_i32m1(vert + c, vs, vl);
            c += vl;
        }

        if (cols == 1) {
            out[r][0] = (int)vert[0];
        } else if (cols == 2) {
            int s = (int)(vert[0] + vert[1]);
            out[r][0] = s;
            out[r][1] = s;
        } else {
            out[r][0] = (int)(vert[0] + vert[1]);
            out[r][cols - 1] = (int)(vert[cols - 2] + vert[cols - 1]);

            int cc = 1;
            int32_t *out_row = (int32_t *)(void *)out[r];
            while (cc < cols - 1) {
                size_t avl = (size_t)((cols - 1) - cc);
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vint32m1_t vleft = __riscv_vle32_v_i32m1(vert + (size_t)(cc - 1), vl);
                vint32m1_t vcen = __riscv_vle32_v_i32m1(vert + (size_t)cc, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(vert + (size_t)(cc + 1), vl);

                vint32m1_t vs = __riscv_vadd_vv_i32m1(vleft, vcen, vl);
                vs = __riscv_vadd_vv_i32m1(vs, vright, vl);
                __riscv_vse32_v_i32m1(out_row + cc, vs, vl);

                cc += (int)vl;
            }
        }

        if (r + 1 < rows) {
            int32_t *tmp = d_prev;
            d_prev = d_cur;
            d_cur = d_next;
            d_next = tmp;

            if (r + 2 < rows) {
                for (int cc = 0; cc < cols; ++cc) {
                    long long v = (long long)in[r + 2][cc];
                    if (v < 0) v = -v;
                    int s = 0;
                    while (v != 0) {
                        s += (int)(v % 10);
                        v /= 10;
                    }
                    d_next[cc] = (int32_t)s;
                }
            }
        }
    }
}
