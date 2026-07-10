/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7272
 * Dataset record id: teacher::codenet_552ded655c2622ec_variant_b::grounded_direct_v1
 * sample_id: codenet_552ded655c2622ec_variant_b
 * split: test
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
int build_nucleotide_feature_maps(const char *src, int rows, int cols, int src_stride,
                                  unsigned char *codes, int code_stride,
                                  int *neigh_sum, int sum_stride)
{
    int r, c, rr, cc;
    int invalid = 0;

    for (r = 0; r < rows; ++r) {
        const char *src_row = src + r * src_stride;
        unsigned char *code_row = codes + r * code_stride;
        for (c = 0; c < cols; ++c) {
            unsigned char code;
            switch (src_row[c]) {
                case 'A':
                    code = 1;
                    break;
                case 'C':
                    code = 2;
                    break;
                case 'G':
                    code = 3;
                    break;
                case 'T':
                case 'U':
                    code = 4;
                    break;
                default:
                    code = 0;
                    ++invalid;
                    break;
            }
            code_row[c] = code;
        }
    }

    for (r = 0; r < rows; ++r) {
        int *sum_row = neigh_sum + r * sum_stride;
        int r_begin = (r > 0) ? (r - 1) : 0;
        int r_end = (r + 1 < rows) ? (r + 1) : (rows - 1);

        for (c = 0; c < cols; ++c) {
            int c_begin = (c > 0) ? (c - 1) : 0;
            int c_end = (c + 1 < cols) ? (c + 1) : (cols - 1);
            int acc = 0;

            for (rr = r_begin; rr <= r_end; ++rr) {
                const unsigned char *nbr_row = codes + rr * code_stride;
                for (cc = c_begin; cc <= c_end; ++cc) {
                    acc += (int)nbr_row[cc];
                }
            }

            sum_row[c] = acc;
        }
    }

    return invalid;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_nucleotide_feature_maps(const char *src, int rows, int cols, int src_stride, unsigned char *codes, int code_stride, int *neigh_sum, int sum_stride)
{
    int r, c, rr, cc;
    int invalid = 0;

    for (r = 0; r < rows; ++r) {
        const char *src_row = src + r * src_stride;
        unsigned char *code_row = codes + r * code_stride;
        for (c = 0; c < cols; ++c) {
            unsigned char code;
            switch (src_row[c]) {
                case 'A': code = 1; break;
                case 'C': code = 2; break;
                case 'G': code = 3; break;
                case 'T':
                case 'U': code = 4; break;
                default: code = 0; ++invalid; break;
            }
            code_row[c] = code;
        }
    }

    if (rows <= 0 || cols <= 0) {
        return invalid;
    }

    int32_t *rowbuf = (int32_t *)malloc((size_t)cols * 3u * sizeof(int32_t));
    if (!rowbuf) {
        for (r = 0; r < rows; ++r) {
            int *sum_row = neigh_sum + r * sum_stride;
            int r_begin = (r > 0) ? (r - 1) : 0;
            int r_end = (r + 1 < rows) ? (r + 1) : (rows - 1);

            for (c = 0; c < cols; ++c) {
                int c_begin = (c > 0) ? (c - 1) : 0;
                int c_end = (c + 1 < cols) ? (c + 1) : (cols - 1);
                int acc = 0;

                for (rr = r_begin; rr <= r_end; ++rr) {
                    const unsigned char *nbr_row = codes + rr * code_stride;
                    for (cc = c_begin; cc <= c_end; ++cc) {
                        acc += (int)nbr_row[cc];
                    }
                }
                sum_row[c] = acc;
            }
        }
        return invalid;
    }

    for (r = 0; r < rows; ++r) {
        int *sum_row = neigh_sum + r * sum_stride;
        int r_begin = (r > 0) ? (r - 1) : 0;
        int r_end = (r + 1 < rows) ? (r + 1) : (rows - 1);

        int32_t *top_row = rowbuf;
        int32_t *mid_row = rowbuf + cols;
        int32_t *bot_row = rowbuf + 2 * cols;

        const unsigned char *top_src = (r > 0) ? (codes + (r - 1) * code_stride) : (const unsigned char *)0;
        const unsigned char *mid_src = codes + r * code_stride;
        const unsigned char *bot_src = (r + 1 < rows) ? (codes + (r + 1) * code_stride) : (const unsigned char *)0;

        for (c = 0; c < cols; ++c) {
            top_row[c] = top_src ? (int32_t)top_src[c] : 0;
            mid_row[c] = (int32_t)mid_src[c];
            bot_row[c] = bot_src ? (int32_t)bot_src[c] : 0;
        }

        if (cols == 1) {
            int acc = 0;
            for (rr = r_begin; rr <= r_end; ++rr) {
                acc += (int)codes[rr * code_stride];
            }
            sum_row[0] = acc;
            continue;
        }

        for (c = 0; c < cols; c += (cols - 1)) {
            int c_begin = (c > 0) ? (c - 1) : 0;
            int c_end = (c + 1 < cols) ? (c + 1) : (cols - 1);
            int acc = 0;
            for (rr = r_begin; rr <= r_end; ++rr) {
                const unsigned char *nbr_row = codes + rr * code_stride;
                for (cc = c_begin; cc <= c_end; ++cc) {
                    acc += (int)nbr_row[cc];
                }
            }
            sum_row[c] = acc;
        }

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t t0 = __riscv_vle32_v_i32m1((const int32_t *)(top_row + c - 1), vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1((const int32_t *)(top_row + c), vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1((const int32_t *)(top_row + c + 1), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, t0, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, t1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, t2, vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(mid_row + c - 1), vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(mid_row + c), vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(mid_row + c + 1), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, m0, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, m1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, m2, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(bot_row + c - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(bot_row + c), vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(bot_row + c + 1), vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, b0, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, b1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, b2, vl);

            __riscv_vse32_v_i32m1((int32_t *)(sum_row + c), sumv, vl);
            c += (int)vl;
        }
    }

    free(rowbuf);
    return invalid;
}
