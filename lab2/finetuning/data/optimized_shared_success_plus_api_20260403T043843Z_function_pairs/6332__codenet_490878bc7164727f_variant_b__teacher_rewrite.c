/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6332
 * Dataset record id: teacher::codenet_490878bc7164727f_variant_b::skeleton_first_v1
 * sample_id: codenet_490878bc7164727f_variant_b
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
void unpack_blocks_and_accumulate_3x3(const unsigned long long *packed,
                                      int rows,
                                      int cols,
                                      unsigned char *matrix,
                                      unsigned short *out_sum)
{
    if (!packed || !matrix || !out_sum || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        unsigned long long block = packed[idx / 8];
        int shift = (idx % 8) * 8;
        matrix[idx] = (unsigned char)((block >> shift) & 0xFFULL);
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            unsigned int acc = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    acc += matrix[base + cc];
                }
            }

            out_sum[r * cols + c] = (unsigned short)acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void unpack_blocks_and_accumulate_3x3(const unsigned long long *packed,
                                      int rows,
                                      int cols,
                                      unsigned char *matrix,
                                      unsigned short *out_sum)
{
    if (!packed || !matrix || !out_sum || rows <= 0 || cols <= 0) {
        return;
    }

    const int total = rows * cols;
    if (total > 0) {
        const uint8_t *src = (const uint8_t *)packed;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(total - idx));
            vuint8m8_t v = __riscv_vle8_v_u8m8(src + idx, vl);
            __riscv_vse8_v_u8m8((uint8_t *)matrix + idx, v, vl);
            idx += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                unsigned int acc = 0;

                for (int rr = r0; rr <= r1; ++rr) {
                    int base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        acc += matrix[base + cc];
                    }
                }

                out_sum[r * cols + c] = (unsigned short)acc;
            }
        }
        return;
    }

    {
        const int r = 0;
        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            unsigned int acc = 0;
            for (int rr = 0; rr <= 1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    acc += matrix[base + cc];
                }
            }
            out_sum[c] = (unsigned short)acc;
        }
    }

    {
        const int r = rows - 1;
        const int rb0 = rows - 2;
        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            unsigned int acc = 0;
            for (int rr = rb0; rr <= r; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    acc += matrix[base + cc];
                }
            }
            out_sum[r * cols + c] = (unsigned short)acc;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        const uint8_t *p0 = (const uint8_t *)matrix + (r - 1) * cols;
        const uint8_t *p1 = (const uint8_t *)matrix + r * cols;
        const uint8_t *p2 = (const uint8_t *)matrix + (r + 1) * cols;
        uint16_t *outp = (uint16_t *)out_sum + r * cols;

        {
            unsigned int acc = 0;
            for (int rr = -1; rr <= 1; ++rr) {
                const uint8_t *pr = (const uint8_t *)matrix + (r + rr) * cols;
                acc += pr[0];
                acc += pr[1];
            }
            outp[0] = (uint16_t)acc;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)((cols - 1) - c));

            vuint8m1_t p0l = __riscv_vle8_v_u8m1(p0 + c - 1, vl);
            vuint8m1_t p0m = __riscv_vle8_v_u8m1(p0 + c, vl);
            vuint8m1_t p0r = __riscv_vle8_v_u8m1(p0 + c + 1, vl);

            vuint8m1_t p1l = __riscv_vle8_v_u8m1(p1 + c - 1, vl);
            vuint8m1_t p1m = __riscv_vle8_v_u8m1(p1 + c, vl);
            vuint8m1_t p1r = __riscv_vle8_v_u8m1(p1 + c + 1, vl);

            vuint8m1_t p2l = __riscv_vle8_v_u8m1(p2 + c - 1, vl);
            vuint8m1_t p2m = __riscv_vle8_v_u8m1(p2 + c, vl);
            vuint8m1_t p2r = __riscv_vle8_v_u8m1(p2 + c + 1, vl);

            vuint16m2_t sum = __riscv_vmv_v_x_u16m2(0, vl);
            sum = __riscv_vwmaccu_vx_u16m2(sum, 1, p0l, vl);
            sum = __riscv_vwmaccu_vx_u16m2(sum, 1, p0m, vl);
            sum = __riscv_vwmaccu_vx_u16m2(sum, 1, p0r, vl);
            sum = __riscv_vwmaccu_vx_u16m2(sum, 1, p1l, vl);
            sum = __riscv_vwmaccu_vx_u16m2(sum, 1, p1m, vl);
            sum = __riscv_vwmaccu_vx_u16m2(sum, 1, p1r, vl);
            sum = __riscv_vwmaccu_vx_u16m2(sum, 1, p2l, vl);
            sum = __riscv_vwmaccu_vx_u16m2(sum, 1, p2m, vl);
            sum = __riscv_vwmaccu_vx_u16m2(sum, 1, p2r, vl);

            __riscv_vse16_v_u16m2(outp + c, sum, vl);
            c += (int)vl;
        }

        {
            unsigned int acc = 0;
            for (int rr = -1; rr <= 1; ++rr) {
                const uint8_t *pr = (const uint8_t *)matrix + (r + rr) * cols;
                acc += pr[cols - 2];
                acc += pr[cols - 1];
            }
            outp[cols - 1] = (uint16_t)acc;
        }
    }
}
