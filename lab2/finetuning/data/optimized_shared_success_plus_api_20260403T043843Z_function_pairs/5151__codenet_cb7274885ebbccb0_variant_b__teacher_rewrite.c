/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5151
 * Dataset record id: teacher::codenet_cb7274885ebbccb0_variant_b::grounded_direct_v1
 * sample_id: codenet_cb7274885ebbccb0_variant_b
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
void compact_rows_and_neighbor_count(const char *src, int rows, int cols, int src_stride,
                                     char *compacted, int compacted_stride,
                                     int *neighbor_count, int neighbor_stride)
{
    int r, c;

    if (!src || !compacted || !neighbor_count || rows <= 0 || cols <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        int write = 0;
        const char *src_row = src + r * src_stride;
        char *dst_row = compacted + r * compacted_stride;

        for (c = 0; c < cols; ++c) {
            dst_row[c] = '\0';
        }

        for (c = 0; c < cols; ++c) {
            char ch = src_row[c];
            if (ch != 'B') {
                if (write < cols) {
                    dst_row[write] = ch;
                    ++write;
                }
            } else if (write > 0) {
                --write;
                dst_row[write] = '\0';
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int rs = (r > 0) ? (r - 1) : r;
            int re = (r + 1 < rows) ? (r + 1) : r;
            int cs = (c > 0) ? (c - 1) : c;
            int ce = (c + 1 < cols) ? (c + 1) : c;
            int rr, cc;
            int sum = 0;

            for (rr = rs; rr <= re; ++rr) {
                const char *row_ptr = compacted + rr * compacted_stride;
                for (cc = cs; cc <= ce; ++cc) {
                    if (row_ptr[cc] != '\0') {
                        ++sum;
                    }
                }
            }

            neighbor_count[r * neighbor_stride + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_rows_and_neighbor_count(const char *src, int rows, int cols, int src_stride, char *compacted, int compacted_stride, int *neighbor_count, int neighbor_stride)
{
    int r, c;

    if (!src || !compacted || !neighbor_count || rows <= 0 || cols <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        int write = 0;
        const char *src_row = src + r * src_stride;
        char *dst_row = compacted + r * compacted_stride;

        for (c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - c));
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(dst_row + c), vzero, vl);
            c += (int)vl;
        }

        for (c = 0; c < cols; ++c) {
            char ch = src_row[c];
            if (ch != 'B') {
                if (write < cols) {
                    dst_row[write] = ch;
                    ++write;
                }
            } else if (write > 0) {
                --write;
                dst_row[write] = '\0';
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        int top[cols + 2];
        int mid[cols + 2];
        int bot[cols + 2];
        const char *mid_row = compacted + r * compacted_stride;
        int *out_row = neighbor_count + r * neighbor_stride;

        top[0] = 0;
        mid[0] = 0;
        bot[0] = 0;

        if (r > 0) {
            const char *top_row = compacted + (r - 1) * compacted_stride;
            for (c = 0; c < cols; ++c) {
                top[c + 1] = (top_row[c] != '\0');
            }
        } else {
            for (c = 0; c < cols; ++c) {
                top[c + 1] = 0;
            }
        }

        for (c = 0; c < cols; ++c) {
            mid[c + 1] = (mid_row[c] != '\0');
        }

        if (r + 1 < rows) {
            const char *bot_row = compacted + (r + 1) * compacted_stride;
            for (c = 0; c < cols; ++c) {
                bot[c + 1] = (bot_row[c] != '\0');
            }
        } else {
            for (c = 0; c < cols; ++c) {
                bot[c + 1] = 0;
            }
        }

        top[cols + 1] = 0;
        mid[cols + 1] = 0;
        bot[cols + 1] = 0;

        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t t0 = __riscv_vle32_v_i32m1(top + c, vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(top + c + 1, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(top + c + 2, vl);
            vint32m1_t m0 = __riscv_vle32_v_i32m1(mid + c, vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(mid + c + 1, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + c + 2, vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1(bot + c, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(bot + c + 1, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + c + 2, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

            __riscv_vse32_v_i32m1(out_row + c, sum, vl);
            c += (int)vl;
        }
    }
}
