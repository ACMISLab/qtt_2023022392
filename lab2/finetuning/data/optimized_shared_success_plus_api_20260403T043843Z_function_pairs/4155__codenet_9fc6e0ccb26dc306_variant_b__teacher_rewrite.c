/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4155
 * Dataset record id: teacher::codenet_9fc6e0ccb26dc306_variant_b::grounded_direct_v1
 * sample_id: codenet_9fc6e0ccb26dc306_variant_b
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
void median3x3_clamped_u8(const unsigned char *src, unsigned char *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            unsigned char window[9];
            int w = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0) {
                    rr = 0;
                } else if (rr >= rows) {
                    rr = rows - 1;
                }

                const unsigned char *row_ptr = src + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0) {
                        cc = 0;
                    } else if (cc >= cols) {
                        cc = cols - 1;
                    }
                    window[w++] = row_ptr[cc];
                }
            }

            for (int i = 1; i < 9; ++i) {
                unsigned char key = window[i];
                int j = i - 1;
                while (j >= 0 && window[j] > key) {
                    window[j + 1] = window[j];
                    --j;
                }
                window[j + 1] = key;
            }

            dst[r * cols + c] = window[4];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void median3x3_clamped_u8(const unsigned char *src, unsigned char *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int rr0 = (r > 0) ? (r - 1) : 0;
        int rr2 = (r + 1 < rows) ? (r + 1) : (rows - 1);

        const unsigned char *row0 = src + rr0 * cols;
        const unsigned char *row1 = src + r * cols;
        const unsigned char *row2 = src + rr2 * cols;
        unsigned char *out_row = dst + r * cols;

        if (cols < 3) {
            for (int c = 0; c < cols; ++c) {
                unsigned char window[9];
                int w = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0) rr = 0;
                    if (rr >= rows) rr = rows - 1;
                    const unsigned char *rp = src + rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0) cc = 0;
                        if (cc >= cols) cc = cols - 1;
                        window[w++] = rp[cc];
                    }
                }
                for (int i = 1; i < 9; ++i) {
                    unsigned char key = window[i];
                    int j = i - 1;
                    while (j >= 0 && window[j] > key) {
                        window[j + 1] = window[j];
                        --j;
                    }
                    window[j + 1] = key;
                }
                out_row[c] = window[4];
            }
            continue;
        }

        for (int bc = 0; bc < cols; bc += (cols - 1)) {
            int c = bc;
            unsigned char window[9];
            int w = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0) rr = 0;
                if (rr >= rows) rr = rows - 1;
                const unsigned char *rp = src + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0) cc = 0;
                    if (cc >= cols) cc = cols - 1;
                    window[w++] = rp[cc];
                }
            }
            for (int i = 1; i < 9; ++i) {
                unsigned char key = window[i];
                int j = i - 1;
                while (j >= 0 && window[j] > key) {
                    window[j + 1] = window[j];
                    --j;
                }
                window[j + 1] = key;
            }
            out_row[c] = window[4];
        }

        int c = 1;
        const int inner_end = cols - 1;
        while (c < inner_end) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(inner_end - c));

            vuint8m1_t a0 = __riscv_vle8_v_u8m1(row0 + c - 1, vl);
            vuint8m1_t a1 = __riscv_vle8_v_u8m1(row0 + c, vl);
            vuint8m1_t a2 = __riscv_vle8_v_u8m1(row0 + c + 1, vl);
            vuint8m1_t b0 = __riscv_vle8_v_u8m1(row1 + c - 1, vl);
            vuint8m1_t b1 = __riscv_vle8_v_u8m1(row1 + c, vl);
            vuint8m1_t b2 = __riscv_vle8_v_u8m1(row1 + c + 1, vl);
            vuint8m1_t c0 = __riscv_vle8_v_u8m1(row2 + c - 1, vl);
            vuint8m1_t c1 = __riscv_vle8_v_u8m1(row2 + c, vl);
            vuint8m1_t c2 = __riscv_vle8_v_u8m1(row2 + c + 1, vl);

            vuint8m1_t mn = __riscv_vminu_vv_u8m1(a0, a1, vl);
            vuint8m1_t mx = __riscv_vmaxu_vv_u8m1(a0, a1, vl);
            a0 = mn;
            a1 = mx;
            mn = __riscv_vminu_vv_u8m1(a1, a2, vl);
            mx = __riscv_vmaxu_vv_u8m1(a1, a2, vl);
            a1 = mn;
            a2 = mx;
            mn = __riscv_vminu_vv_u8m1(a0, a1, vl);
            mx = __riscv_vmaxu_vv_u8m1(a0, a1, vl);
            a0 = mn;
            a1 = mx;

            mn = __riscv_vminu_vv_u8m1(b0, b1, vl);
            mx = __riscv_vmaxu_vv_u8m1(b0, b1, vl);
            b0 = mn;
            b1 = mx;
            mn = __riscv_vminu_vv_u8m1(b1, b2, vl);
            mx = __riscv_vmaxu_vv_u8m1(b1, b2, vl);
            b1 = mn;
            b2 = mx;
            mn = __riscv_vminu_vv_u8m1(b0, b1, vl);
            mx = __riscv_vmaxu_vv_u8m1(b0, b1, vl);
            b0 = mn;
            b1 = mx;

            mn = __riscv_vminu_vv_u8m1(c0, c1, vl);
            mx = __riscv_vmaxu_vv_u8m1(c0, c1, vl);
            c0 = mn;
            c1 = mx;
            mn = __riscv_vminu_vv_u8m1(c1, c2, vl);
            mx = __riscv_vmaxu_vv_u8m1(c1, c2, vl);
            c1 = mn;
            c2 = mx;
            mn = __riscv_vminu_vv_u8m1(c0, c1, vl);
            mx = __riscv_vmaxu_vv_u8m1(c0, c1, vl);
            c0 = mn;
            c1 = mx;

            vuint8m1_t max_min = __riscv_vmaxu_vv_u8m1(a0, b0, vl);
            max_min = __riscv_vmaxu_vv_u8m1(max_min, c0, vl);
            vuint8m1_t min_max = __riscv_vminu_vv_u8m1(a2, b2, vl);
            min_max = __riscv_vminu_vv_u8m1(min_max, c2, vl);

            vuint8m1_t m0 = a1;
            vuint8m1_t m1 = b1;
            vuint8m1_t m2 = c1;
            mn = __riscv_vminu_vv_u8m1(m0, m1, vl);
            mx = __riscv_vmaxu_vv_u8m1(m0, m1, vl);
            m0 = mn;
            m1 = mx;
            mn = __riscv_vminu_vv_u8m1(m1, m2, vl);
            mx = __riscv_vmaxu_vv_u8m1(m1, m2, vl);
            m1 = mn;
            m2 = mx;
            mn = __riscv_vminu_vv_u8m1(m0, m1, vl);
            mx = __riscv_vmaxu_vv_u8m1(m0, m1, vl);
            m0 = mn;
            m1 = mx;

            vuint8m1_t d0 = max_min;
            vuint8m1_t d1 = m1;
            vuint8m1_t d2 = min_max;
            mn = __riscv_vminu_vv_u8m1(d0, d1, vl);
            mx = __riscv_vmaxu_vv_u8m1(d0, d1, vl);
            d0 = mn;
            d1 = mx;
            mn = __riscv_vminu_vv_u8m1(d1, d2, vl);
            mx = __riscv_vmaxu_vv_u8m1(d1, d2, vl);
            d1 = mn;
            d2 = mx;
            mn = __riscv_vminu_vv_u8m1(d0, d1, vl);
            mx = __riscv_vmaxu_vv_u8m1(d0, d1, vl);
            d0 = mn;
            d1 = mx;

            __riscv_vse8_v_u8m1(out_row + c, d1, vl);
            c += (int)vl;
        }
    }
}
