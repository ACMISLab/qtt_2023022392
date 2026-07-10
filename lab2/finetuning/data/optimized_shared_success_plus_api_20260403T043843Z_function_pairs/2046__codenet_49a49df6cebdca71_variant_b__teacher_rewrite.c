/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2046
 * Dataset record id: teacher::codenet_49a49df6cebdca71_variant_b::grounded_direct_v1
 * sample_id: codenet_49a49df6cebdca71_variant_b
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
void decode_binary_matrix_block_sum(const unsigned long long *encoded, int rows, int cols, int in_stride, int *out, int out_stride) {
    if (!encoded || !out || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int block_sum = 0;
            int rr = r;
            int rr_end = (r + 1 < rows) ? (r + 1) : (rows - 1);

            while (rr <= rr_end) {
                int cc = c;
                int cc_end = (c + 1 < cols) ? (c + 1) : (cols - 1);

                while (cc <= cc_end) {
                    unsigned long long number = encoded[rr * in_stride + cc];
                    int decoded = 0;
                    int bit_weight = 1;

                    while (number > 0ULL) {
                        decoded += (int)(number % 10ULL) * bit_weight;
                        bit_weight <<= 1;
                        number /= 10ULL;
                    }

                    block_sum += decoded;
                    cc++;
                }

                rr++;
            }

            out[r * out_stride + c] = block_sum;
            c++;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void decode_binary_matrix_block_sum(const unsigned long long *encoded, int rows, int cols, int in_stride, int *out, int out_stride)
{
    if (!encoded || !out || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int decoded_row0[cols];
        int decoded_row1[cols];

        const unsigned long long *src0 = encoded + (size_t)r * (size_t)in_stride;
        for (int c = 0; c < cols; ++c) {
            unsigned long long number = src0[c];
            int decoded = 0;
            int bit_weight = 1;
            while (number > 0ULL) {
                decoded += (int)(number % 10ULL) * bit_weight;
                bit_weight <<= 1;
                number /= 10ULL;
            }
            decoded_row0[c] = decoded;
        }

        int rr_end = (r + 1 < rows) ? (r + 1) : (rows - 1);
        int has_row1 = (rr_end != r);
        if (has_row1) {
            const unsigned long long *src1 = encoded + (size_t)rr_end * (size_t)in_stride;
            for (int c = 0; c < cols; ++c) {
                unsigned long long number = src1[c];
                int decoded = 0;
                int bit_weight = 1;
                while (number > 0ULL) {
                    decoded += (int)(number % 10ULL) * bit_weight;
                    bit_weight <<= 1;
                    number /= 10ULL;
                }
                decoded_row1[c] = decoded;
            }
        }

        int c = 0;
        int vector_limit = cols - 1;
        while (c < vector_limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vector_limit - c));

            vint32m1_t r0c = __riscv_vle32_v_i32m1((const int32_t *)(decoded_row0 + c), vl);
            vint32m1_t r0n = __riscv_vle32_v_i32m1((const int32_t *)(decoded_row0 + c + 1), vl);
            vint32m1_t sumv = __riscv_vadd_vv_i32m1(r0c, r0n, vl);

            if (has_row1) {
                vint32m1_t r1c = __riscv_vle32_v_i32m1((const int32_t *)(decoded_row1 + c), vl);
                vint32m1_t r1n = __riscv_vle32_v_i32m1((const int32_t *)(decoded_row1 + c + 1), vl);
                vint32m1_t sumv1 = __riscv_vadd_vv_i32m1(r1c, r1n, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, sumv1, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(out + (size_t)r * (size_t)out_stride + (size_t)c), sumv, vl);

            c += (int)vl;
        }

        int last = cols - 1;
        int tail_sum = decoded_row0[last];
        if (has_row1) {
            tail_sum += decoded_row1[last];
        }
        out[r * out_stride + last] = tail_sum;
    }
}
