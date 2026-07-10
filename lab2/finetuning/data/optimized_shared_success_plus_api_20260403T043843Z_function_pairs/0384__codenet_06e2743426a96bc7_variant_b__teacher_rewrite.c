/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0384
 * Dataset record id: teacher::codenet_06e2743426a96bc7_variant_b::grounded_direct_v1
 * sample_id: codenet_06e2743426a96bc7_variant_b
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
int longest_increasing_3x3_band(const int *matrix, int rows, int cols, int stride)
{
    int best = 0;
    int r, c, dr, dc;

    if (!matrix || rows < 3 || cols < 3 || stride < cols)
        return 0;

    for (r = 1; r < rows - 1; ++r) {
        int prev_sum = 0;
        int has_prev = 0;
        int run = 1;

        for (c = 1; c < cols - 1; ++c) {
            int sum = 0;

            for (dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * stride + (c - 1);
                for (dc = 0; dc < 3; ++dc)
                    sum += row_ptr[dc];
            }

            if (has_prev) {
                if (sum > prev_sum)
                    run++;
                else
                    run = 1;
            } else {
                run = 1;
                has_prev = 1;
            }

            if (run > best)
                best = run;

            prev_sum = sum;
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int longest_increasing_3x3_band(const int *matrix, int rows, int cols, int stride)
{
    int best = 0;

    if (!matrix || rows < 3 || cols < 3 || stride < cols)
        return 0;

    const int count = cols - 2;
    for (int r = 1; r < rows - 1; ++r) {
        const int *row0 = matrix + (r - 1) * stride;
        const int *row1 = matrix + r * stride;
        const int *row2 = matrix + (r + 1) * stride;

        int run_prev = 1;
        int prev_sum_last = 0;

        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

            vint32m1_t r00 = __riscv_vle32_v_i32m1(row0 + i, vl);
            vint32m1_t r01 = __riscv_vle32_v_i32m1(row0 + i + 1, vl);
            vint32m1_t r02 = __riscv_vle32_v_i32m1(row0 + i + 2, vl);

            vint32m1_t r10 = __riscv_vle32_v_i32m1(row1 + i, vl);
            vint32m1_t r11 = __riscv_vle32_v_i32m1(row1 + i + 1, vl);
            vint32m1_t r12 = __riscv_vle32_v_i32m1(row1 + i + 2, vl);

            vint32m1_t r20 = __riscv_vle32_v_i32m1(row2 + i, vl);
            vint32m1_t r21 = __riscv_vle32_v_i32m1(row2 + i + 1, vl);
            vint32m1_t r22 = __riscv_vle32_v_i32m1(row2 + i + 2, vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(r00, r01, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, r02, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(r10, r11, vl);
            s1 = __riscv_vadd_vv_i32m1(s1, r12, vl);
            vint32m1_t s2 = __riscv_vadd_vv_i32m1(r20, r21, vl);
            s2 = __riscv_vadd_vv_i32m1(s2, r22, vl);

            vint32m1_t sum_vec = __riscv_vadd_vv_i32m1(s0, s1, vl);
            sum_vec = __riscv_vadd_vv_i32m1(sum_vec, s2, vl);

            int insert = (i == 0) ? __riscv_vmv_x_s_i32m1_i32(sum_vec) : prev_sum_last;
            vint32m1_t prev_vec = __riscv_vslide1up_vx_i32m1(sum_vec, insert, vl);
            vbool32_t inc_mask = __riscv_vmsgt_vv_i32m1_b32(sum_vec, prev_vec, vl);

            int vl_bits = (int)vl;
            int word_count = (vl_bits + 63) >> 6;
            unsigned long long bitbuf[word_count];
            __riscv_vsm_v_b32((unsigned char *)bitbuf, inc_mask, vl);

            int prefix = 0;
            {
                int rem = vl_bits & 63;
                for (int w = 0; w < word_count; ++w) {
                    int used = (w == word_count - 1 && rem) ? rem : 64;
                    unsigned long long mask =
                        (used == 64) ? ~0ULL : ((1ULL << used) - 1ULL);
                    unsigned long long x = bitbuf[w] & mask;
                    if (x == mask) {
                        prefix += used;
                    } else {
                        prefix += __builtin_ctzll(~x);
                        break;
                    }
                }
            }

            int suffix = 0;
            {
                int rem = vl_bits & 63;
                for (int w = word_count - 1; w >= 0; --w) {
                    int used = (w == word_count - 1 && rem) ? rem : 64;
                    unsigned long long mask =
                        (used == 64) ? ~0ULL : ((1ULL << used) - 1ULL);
                    unsigned long long x = bitbuf[w] & mask;
                    if (x == mask) {
                        suffix += used;
                    } else {
                        unsigned long long xshift = (used == 64) ? x : (x << (64 - used));
                        suffix += __builtin_clzll(~xshift);
                        break;
                    }
                }
            }

            int cur = 0;
            int lmax = 0;
            {
                int rem = vl_bits & 63;
                for (int w = 0; w < word_count; ++w) {
                    int used = (w == word_count - 1 && rem) ? rem : 64;
                    unsigned long long mask =
                        (used == 64) ? ~0ULL : ((1ULL << used) - 1ULL);
                    unsigned long long x = bitbuf[w] & mask;

                    if (x == mask) {
                        cur += used;
                        if (cur > lmax)
                            lmax = cur;
                        continue;
                    }

                    int pre = __builtin_ctzll(~x);
                    unsigned long long xshift = (used == 64) ? x : (x << (64 - used));
                    int suf = __builtin_clzll(~xshift);

                    unsigned long long y = x;
                    int word_max = 0;
                    while (y) {
                        y &= (y << 1);
                        word_max++;
                    }

                    int cross = cur + pre;
                    if (cross > lmax)
                        lmax = cross;
                    if (word_max > lmax)
                        lmax = word_max;
                    cur = suf;
                }
            }

            int chunk_best = lmax ? (lmax + 1) : 1;
            if (prefix) {
                int first_best = run_prev + prefix;
                if (first_best > chunk_best)
                    chunk_best = first_best;
            }
            if (chunk_best > best)
                best = chunk_best;

            if (suffix == 0) {
                run_prev = 1;
            } else if (prefix == vl_bits) {
                run_prev += vl_bits;
            } else {
                run_prev = suffix + 1;
            }

            vint32m1_t last_vec = __riscv_vslidedown_vx_i32m1(sum_vec, vl - 1, vl);
            prev_sum_last = __riscv_vmv_x_s_i32m1_i32(last_vec);

            i += (int)vl;
        }
    }

    return best;
}
