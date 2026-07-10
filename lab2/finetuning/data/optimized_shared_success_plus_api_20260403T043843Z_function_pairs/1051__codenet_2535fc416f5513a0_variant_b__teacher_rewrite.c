/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1051
 * Dataset record id: teacher::codenet_2535fc416f5513a0_variant_b::grounded_direct_v1
 * sample_id: codenet_2535fc416f5513a0_variant_b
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
int longest_dense_run_3x3(const int *matrix, int rows, int cols, int threshold)
{
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int best = 0;

    for (int r = 1; r < rows - 1; ++r) {
        int streak = 0;

        for (int c = 1; c < cols - 1; ++c) {
            int local_sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    local_sum += matrix[base + c + dc];
                }
            }

            int center = matrix[r * cols + c];
            if (center != 0 && local_sum >= threshold) {
                ++streak;
                if (streak > best) {
                    best = streak;
                }
            } else {
                streak = 0;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int longest_dense_run_3x3(const int *matrix, int rows, int cols, int threshold)
{
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int best = 0;
    int c_limit = cols - 1;

    for (int r = 1; r < rows - 1; ++r) {
        int streak = 0;
        int c = 1;

        const int *row_top = matrix + (r - 1) * cols;
        const int *row_mid = matrix + r * cols;
        const int *row_bot = matrix + (r + 1) * cols;

        while (c < c_limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c_limit - c));

            vint32m1_t t0 = __riscv_vle32_v_i32m1(row_top + c - 1, vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(row_top + c, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(row_top + c + 1, vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1(row_mid + c - 1, vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(row_mid + c, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(row_mid + c + 1, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(row_bot + c - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(row_bot + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(row_bot + c + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

            vbool32_t m_center = __riscv_vmsne_vx_i32m1_b32(m1, 0, vl);
            vbool32_t m_thresh = __riscv_vmsge_vx_i32m1_b32(sum, threshold, vl);
            vbool32_t m_ok = __riscv_vmand_mm_b32(m_center, m_thresh, vl);

            size_t nbytes = (vl + 7u) >> 3;
            uint8_t mbuf[nbytes];
            __riscv_vsm_v_b32(mbuf, m_ok, vl);

            size_t bits_left = vl;
            size_t byte_idx = 0;
            while (bits_left) {
                size_t word_bits = bits_left < 64u ? bits_left : 64u;
                size_t word_bytes = (word_bits + 7u) >> 3;
                uint64_t word = 0;
                for (size_t bi = 0; bi < word_bytes; ++bi) {
                    word |= (uint64_t)mbuf[byte_idx + bi] << (bi * 8u);
                }
                if (word_bits < 64u) {
                    word &= (UINT64_C(1) << word_bits) - UINT64_C(1);
                }

                uint64_t all_ones = word_bits == 64u ? UINT64_MAX
                                                     : ((UINT64_C(1) << word_bits) - UINT64_C(1));
                if (word == all_ones) {
                    streak += (int)word_bits;
                    if (streak > best) {
                        best = streak;
                    }
                } else {
                    int prefix = __builtin_ctzll(~word);
                    int run = streak + prefix;
                    if (run > best) {
                        best = run;
                    }

                    uint64_t y = word;
                    int max_run = 0;
                    while (y) {
                        y &= (y << 1);
                        ++max_run;
                    }
                    if (max_run > best) {
                        best = max_run;
                    }

                    uint64_t w_shift = word << (64u - word_bits);
                    streak = __builtin_clzll(~w_shift);
                }

                bits_left -= word_bits;
                byte_idx += word_bytes;
            }

            c += (int)vl;
        }
    }

    return best;
}
