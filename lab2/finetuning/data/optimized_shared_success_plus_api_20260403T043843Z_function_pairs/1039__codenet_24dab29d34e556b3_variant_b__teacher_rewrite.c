/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1039
 * Dataset record id: teacher::codenet_24dab29d34e556b3_variant_b::grounded_direct_v1
 * sample_id: codenet_24dab29d34e556b3_variant_b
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
int longest_square_streak_from_blocks(const int *matrix, int rows, int cols,
                                      int block_rows, int block_cols,
                                      int value_cap, int *value_seen, int *chain_len) {
    if (!matrix || !value_seen || !chain_len || rows <= 0 || cols <= 0 ||
        block_rows <= 0 || block_cols <= 0 || value_cap < 0) {
        return -1;
    }

    for (int v = 0; v <= value_cap; ++v) {
        value_seen[v] = 0;
        chain_len[v] = 0;
    }

    int max_seen = -1;

    for (int br = 0; br + block_rows <= rows; br += block_rows) {
        for (int bc = 0; bc + block_cols <= cols; bc += block_cols) {
            long long block_sum = 0;

            for (int r = 0; r < block_rows; ++r) {
                int base = (br + r) * cols + bc;
                for (int c = 0; c < block_cols; ++c) {
                    block_sum += matrix[base + c];
                }
            }

            if (block_sum >= 0 && block_sum <= value_cap) {
                int val = (int)block_sum;
                value_seen[val] = 1;
                if (val > max_seen) {
                    max_seen = val;
                }
            }
        }
    }

    if (max_seen < 0) {
        return -1;
    }

    int best = 1;
    for (int v = max_seen; v >= 0; --v) {
        if (!value_seen[v]) {
            continue;
        }

        if (v > 1) {
            long long sq = (long long)v * (long long)v;
            if (sq <= max_seen && sq <= value_cap && value_seen[(int)sq]) {
                chain_len[v] = chain_len[(int)sq] + 1;
            } else {
                chain_len[v] = 1;
            }
        } else {
            chain_len[v] = 1;
        }

        if (chain_len[v] > best) {
            best = chain_len[v];
        }
    }

    return best >= 2 ? best : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int longest_square_streak_from_blocks(const int *matrix, int rows, int cols, int block_rows, int block_cols, int value_cap, int *value_seen, int *chain_len)
{
    if (!matrix || !value_seen || !chain_len || rows <= 0 || cols <= 0 ||
        block_rows <= 0 || block_cols <= 0 || value_cap < 0) {
        return -1;
    }

    for (int v = 0; v <= value_cap; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(value_cap - v + 1));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(value_seen + v), zeros, vl);
        __riscv_vse32_v_i32m1((int32_t *)(chain_len + v), zeros, vl);
        v += (int)vl;
    }

    const size_t vlmax64 = __riscv_vsetvlmax_e64m2();
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax64);
    const vint64m1_t vzero64m1 = __riscv_vmv_v_x_i64m1(0, 1);

    int max_seen = -1;

    for (int br = 0; br + block_rows <= rows; br += block_rows) {
        for (int bc = 0; bc + block_cols <= cols; bc += block_cols) {
            vint64m2_t vsum = vzero64;

            for (int r = 0; r < block_rows; ++r) {
                int base = (br + r) * cols + bc;
                for (int c = 0; c < block_cols; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - c));
                    vint32m1_t vec = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base + c), vl);
                    vint64m2_t wide = __riscv_vwadd_vx_i64m2(vec, 0, vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, wide, vl);
                    c += (int)vl;
                }
            }

            vint64m1_t reduced = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64m1, vlmax64);
            long long block_sum = (long long)__riscv_vmv_x_s_i64m1_i64(reduced);

            if (block_sum >= 0 && block_sum <= value_cap) {
                int val = (int)block_sum;
                value_seen[val] = 1;
                if (val > max_seen) {
                    max_seen = val;
                }
            }
        }
    }

    if (max_seen < 0) {
        return -1;
    }

    int best = 1;
    for (int x = max_seen; x >= 0; --x) {
        if (!value_seen[x]) {
            continue;
        }

        if (x > 1) {
            long long sq = (long long)x * (long long)x;
            if (sq <= max_seen && sq <= value_cap && value_seen[(int)sq]) {
                chain_len[x] = chain_len[(int)sq] + 1;
            } else {
                chain_len[x] = 1;
            }
        } else {
            chain_len[x] = 1;
        }

        if (chain_len[x] > best) {
            best = chain_len[x];
        }
    }

    return best >= 2 ? best : -1;
}
