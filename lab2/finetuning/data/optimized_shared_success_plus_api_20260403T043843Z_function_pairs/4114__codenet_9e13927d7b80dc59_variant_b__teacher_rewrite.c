/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4114
 * Dataset record id: teacher::codenet_9e13927d7b80dc59_variant_b::grounded_direct_v1
 * sample_id: codenet_9e13927d7b80dc59_variant_b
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
int neighborhood_sum_to_hex(int rows, int cols, const int matrix[rows][cols], char hexmap[rows][cols][9]) {
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            unsigned int value = 0U;

            if (r > 0 && r + 1 < rows && c > 0 && c + 1 < cols) {
                long long sum = 0;
                int dr = -1;
                while (dr <= 1) {
                    int dc = -1;
                    while (dc <= 1) {
                        int v = matrix[r + dr][c + dc];
                        if (v < 0) {
                            sum -= (long long)v;
                        } else {
                            sum += (long long)v;
                        }
                        dc++;
                    }
                    dr++;
                }

                if (sum > 4294967295LL) {
                    value = 0xFFFFFFFFU;
                } else {
                    value = (unsigned int)sum;
                }
            }

            char reverse_digits[8];
            int j = 0;
            unsigned int quotient = value;

            if (quotient == 0U) {
                reverse_digits[j++] = '0';
            } else {
                while (quotient != 0U && j < 8) {
                    unsigned int remainder = quotient % 16U;
                    if (remainder < 10U) {
                        reverse_digits[j++] = (char)('0' + remainder);
                    } else {
                        reverse_digits[j++] = (char)('A' + (remainder - 10U));
                    }
                    quotient = quotient / 16U;
                }
            }

            int k = 0;
            while (k < 8) {
                hexmap[r][c][k] = '0';
                k++;
            }

            k = 0;
            while (k < j) {
                hexmap[r][c][7 - k] = reverse_digits[k];
                k++;
            }

            hexmap[r][c][8] = '\0';
            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_sum_to_hex(int rows, int cols, const int matrix[rows][cols], char hexmap[rows][cols][9]) {
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            for (int k = 0; k < 8; ++k) {
                hexmap[r][c][k] = '0';
            }
            hexmap[r][c][8] = '\0';
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    static const uint8_t hexdigits[16] = {
        (uint8_t)'0', (uint8_t)'1', (uint8_t)'2', (uint8_t)'3',
        (uint8_t)'4', (uint8_t)'5', (uint8_t)'6', (uint8_t)'7',
        (uint8_t)'8', (uint8_t)'9', (uint8_t)'A', (uint8_t)'B',
        (uint8_t)'C', (uint8_t)'D', (uint8_t)'E', (uint8_t)'F',
    };

    for (int r = 1; r + 1 < rows; ++r) {
        int c = 1;
        while (c + 1 < cols) {
            size_t avl = (size_t)((cols - 1) - c);
            size_t vl = __riscv_vsetvl_e32m4(avl);

            const uint32_t *p00 = (const uint32_t *)&matrix[r - 1][c - 1];
            const uint32_t *p01 = (const uint32_t *)&matrix[r - 1][c];
            const uint32_t *p02 = (const uint32_t *)&matrix[r - 1][c + 1];
            const uint32_t *p10 = (const uint32_t *)&matrix[r][c - 1];
            const uint32_t *p11 = (const uint32_t *)&matrix[r][c];
            const uint32_t *p12 = (const uint32_t *)&matrix[r][c + 1];
            const uint32_t *p20 = (const uint32_t *)&matrix[r + 1][c - 1];
            const uint32_t *p21 = (const uint32_t *)&matrix[r + 1][c];
            const uint32_t *p22 = (const uint32_t *)&matrix[r + 1][c + 1];

            vuint32m4_t u00 = __riscv_vle32_v_u32m4(p00, vl);
            vuint32m4_t u01 = __riscv_vle32_v_u32m4(p01, vl);
            vuint32m4_t u02 = __riscv_vle32_v_u32m4(p02, vl);
            vuint32m4_t u10 = __riscv_vle32_v_u32m4(p10, vl);
            vuint32m4_t u11 = __riscv_vle32_v_u32m4(p11, vl);
            vuint32m4_t u12 = __riscv_vle32_v_u32m4(p12, vl);
            vuint32m4_t u20 = __riscv_vle32_v_u32m4(p20, vl);
            vuint32m4_t u21 = __riscv_vle32_v_u32m4(p21, vl);
            vuint32m4_t u22 = __riscv_vle32_v_u32m4(p22, vl);

            vuint32m4_t vzero = __riscv_vmv_v_x_u32m4(0, vl);

            vuint32m4_t sb00 = __riscv_vsrl_vx_u32m4(u00, 31, vl);
            vuint32m4_t sm00 = __riscv_vsub_vv_u32m4(vzero, sb00, vl);
            vuint32m4_t a00 = __riscv_vsub_vv_u32m4(__riscv_vxor_vv_u32m4(u00, sm00, vl), sm00, vl);

            vuint32m4_t sb01 = __riscv_vsrl_vx_u32m4(u01, 31, vl);
            vuint32m4_t sm01 = __riscv_vsub_vv_u32m4(vzero, sb01, vl);
            vuint32m4_t a01 = __riscv_vsub_vv_u32m4(__riscv_vxor_vv_u32m4(u01, sm01, vl), sm01, vl);

            vuint32m4_t sb02 = __riscv_vsrl_vx_u32m4(u02, 31, vl);
            vuint32m4_t sm02 = __riscv_vsub_vv_u32m4(vzero, sb02, vl);
            vuint32m4_t a02 = __riscv_vsub_vv_u32m4(__riscv_vxor_vv_u32m4(u02, sm02, vl), sm02, vl);

            vuint32m4_t sb10 = __riscv_vsrl_vx_u32m4(u10, 31, vl);
            vuint32m4_t sm10 = __riscv_vsub_vv_u32m4(vzero, sb10, vl);
            vuint32m4_t a10 = __riscv_vsub_vv_u32m4(__riscv_vxor_vv_u32m4(u10, sm10, vl), sm10, vl);

            vuint32m4_t sb11 = __riscv_vsrl_vx_u32m4(u11, 31, vl);
            vuint32m4_t sm11 = __riscv_vsub_vv_u32m4(vzero, sb11, vl);
            vuint32m4_t a11 = __riscv_vsub_vv_u32m4(__riscv_vxor_vv_u32m4(u11, sm11, vl), sm11, vl);

            vuint32m4_t sb12 = __riscv_vsrl_vx_u32m4(u12, 31, vl);
            vuint32m4_t sm12 = __riscv_vsub_vv_u32m4(vzero, sb12, vl);
            vuint32m4_t a12 = __riscv_vsub_vv_u32m4(__riscv_vxor_vv_u32m4(u12, sm12, vl), sm12, vl);

            vuint32m4_t sb20 = __riscv_vsrl_vx_u32m4(u20, 31, vl);
            vuint32m4_t sm20 = __riscv_vsub_vv_u32m4(vzero, sb20, vl);
            vuint32m4_t a20 = __riscv_vsub_vv_u32m4(__riscv_vxor_vv_u32m4(u20, sm20, vl), sm20, vl);

            vuint32m4_t sb21 = __riscv_vsrl_vx_u32m4(u21, 31, vl);
            vuint32m4_t sm21 = __riscv_vsub_vv_u32m4(vzero, sb21, vl);
            vuint32m4_t a21 = __riscv_vsub_vv_u32m4(__riscv_vxor_vv_u32m4(u21, sm21, vl), sm21, vl);

            vuint32m4_t sb22 = __riscv_vsrl_vx_u32m4(u22, 31, vl);
            vuint32m4_t sm22 = __riscv_vsub_vv_u32m4(vzero, sb22, vl);
            vuint32m4_t a22 = __riscv_vsub_vv_u32m4(__riscv_vxor_vv_u32m4(u22, sm22, vl), sm22, vl);

            vuint32m4_t vsum = __riscv_vsaddu_vv_u32m4(a00, a01, vl);
            vsum = __riscv_vsaddu_vv_u32m4(vsum, a02, vl);
            vsum = __riscv_vsaddu_vv_u32m4(vsum, a10, vl);
            vsum = __riscv_vsaddu_vv_u32m4(vsum, a11, vl);
            vsum = __riscv_vsaddu_vv_u32m4(vsum, a12, vl);
            vsum = __riscv_vsaddu_vv_u32m4(vsum, a20, vl);
            vsum = __riscv_vsaddu_vv_u32m4(vsum, a21, vl);
            vsum = __riscv_vsaddu_vv_u32m4(vsum, a22, vl);

            uint8_t *out = (uint8_t *)&hexmap[r][c][0];

            for (int pos = 0; pos < 8; ++pos) {
                int shift = 28 - 4 * pos;
                vuint16m2_t n16 = __riscv_vnsrl_wx_u16m2(vsum, (unsigned int)shift, vl);
                n16 = __riscv_vand_vx_u16m2(n16, 0xFU, vl);
                vuint8m1_t idx = __riscv_vnsrl_wx_u8m1(n16, 0, vl);
                vuint8m1_t ch = __riscv_vloxei8_v_u8m1(hexdigits, idx, vl);
                __riscv_vsse8_v_u8m1(out + pos, (ptrdiff_t)9, ch, vl);
            }

            c += (int)vl;
        }
    }

    return 0;
}
