/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0414
 * Dataset record id: teacher::codenet_092ae0392922557a_variant_b::grounded_direct_v1
 * sample_id: codenet_092ae0392922557a_variant_b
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
int compute_block_rolling_hashes(const unsigned char *grid, int rows, int cols,
                                 int block_h, int block_w, int base, int mod,
                                 int *row_hash_workspace, int *window_hashes)
{
    if (!grid || !row_hash_workspace || !window_hashes) return -1;
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || mod <= 1) return -1;
    if (block_h > rows || block_w > cols) return 0;

    int out_rows = rows - block_h + 1;
    int out_cols = cols - block_w + 1;

    base %= mod;
    if (base < 0) base += mod;

    int col_factor = 1;
    for (int i = 0; i < block_w - 1; ++i) {
        col_factor = (int)(((long long)col_factor * base) % mod);
    }

    for (int r = 0; r < rows; ++r) {
        int h = 0;
        for (int c = 0; c < block_w; ++c) {
            h = (int)(((long long)base * h + grid[r * cols + c]) % mod);
        }
        row_hash_workspace[r * out_cols] = h;

        for (int c = 1; c < out_cols; ++c) {
            int left = grid[r * cols + (c - 1)];
            int right = grid[r * cols + (c + block_w - 1)];
            long long dropped = ((long long)left * col_factor) % mod;
            long long adjusted = (h - dropped) % mod;
            if (adjusted < 0) adjusted += mod;
            h = (int)(((long long)base * adjusted + right) % mod);
            row_hash_workspace[r * out_cols + c] = h;
        }
    }

    int row_factor = 1;
    for (int i = 0; i < block_h - 1; ++i) {
        row_factor = (int)(((long long)row_factor * base) % mod);
    }

    for (int c = 0; c < out_cols; ++c) {
        int h = 0;
        for (int r = 0; r < block_h; ++r) {
            h = (int)(((long long)base * h + row_hash_workspace[r * out_cols + c]) % mod);
        }
        window_hashes[c] = h;

        for (int r = 1; r < out_rows; ++r) {
            int top = row_hash_workspace[(r - 1) * out_cols + c];
            int bottom = row_hash_workspace[(r + block_h - 1) * out_cols + c];
            long long dropped = ((long long)top * row_factor) % mod;
            long long adjusted = (h - dropped) % mod;
            if (adjusted < 0) adjusted += mod;
            h = (int)(((long long)base * adjusted + bottom) % mod);
            window_hashes[r * out_cols + c] = h;
        }
    }

    return out_rows * out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_rolling_hashes(const unsigned char *grid, int rows, int cols, int block_h, int block_w, int base, int mod, int *row_hash_workspace, int *window_hashes)
{
    if (!grid || !row_hash_workspace || !window_hashes) return -1;
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || mod <= 1) return -1;
    if (block_h > rows || block_w > cols) return 0;

    int out_rows = rows - block_h + 1;
    int out_cols = cols - block_w + 1;

    base %= mod;
    if (base < 0) base += mod;

    int col_factor = 1;
    for (int i = 0; i < block_w - 1; ++i) {
        col_factor = (int)(((long long)col_factor * base) % mod);
    }

    for (int r = 0; r < rows; ++r) {
        int h = 0;
        for (int c = 0; c < block_w; ++c) {
            h = (int)(((long long)base * h + grid[r * cols + c]) % mod);
        }
        row_hash_workspace[r * out_cols] = h;

        for (int c = 1; c < out_cols; ++c) {
            int left = grid[r * cols + (c - 1)];
            int right = grid[r * cols + (c + block_w - 1)];
            long long dropped = ((long long)left * col_factor) % mod;
            long long adjusted = (h - dropped) % mod;
            if (adjusted < 0) adjusted += mod;
            h = (int)(((long long)base * adjusted + right) % mod);
            row_hash_workspace[r * out_cols + c] = h;
        }
    }

    int row_factor = 1;
    for (int i = 0; i < block_h - 1; ++i) {
        row_factor = (int)(((long long)row_factor * base) % mod);
    }

    for (int c = 0; c < out_cols;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(out_cols - c));
        vint32m1_t h_vec = __riscv_vmv_v_x_i32m1(0, vl);

        for (int r = 0; r < block_h; ++r) {
            const int32_t *row_ptr = (const int32_t *)(row_hash_workspace + r * out_cols + c);
            vint32m1_t vrow = __riscv_vle32_v_i32m1(row_ptr, vl);

            vint64m2_t prod = __riscv_vwmul_vx_i64m2(h_vec, base, vl);
            vint64m2_t add = __riscv_vsext_vf2_i64m2(vrow, vl);
            vint64m2_t sum = __riscv_vadd_vv_i64m2(prod, add, vl);
            vint64m2_t rem = __riscv_vrem_vx_i64m2(sum, (int64_t)mod, vl);
            h_vec = __riscv_vnclip_wx_i32m1(rem, 0, 0, vl);
        }

        __riscv_vse32_v_i32m1((int32_t *)(window_hashes + c), h_vec, vl);

        for (int r = 1; r < out_rows; ++r) {
            const int32_t *top_ptr = (const int32_t *)(row_hash_workspace + (r - 1) * out_cols + c);
            const int32_t *bottom_ptr = (const int32_t *)(row_hash_workspace + (r + block_h - 1) * out_cols + c);

            vint32m1_t vtop = __riscv_vle32_v_i32m1(top_ptr, vl);
            vint32m1_t vbottom = __riscv_vle32_v_i32m1(bottom_ptr, vl);

            vint64m2_t dropped64 = __riscv_vwmul_vx_i64m2(vtop, row_factor, vl);
            dropped64 = __riscv_vrem_vx_i64m2(dropped64, (int64_t)mod, vl);
            vint32m1_t dropped = __riscv_vnclip_wx_i32m1(dropped64, 0, 0, vl);

            vint32m1_t adjusted = __riscv_vsub_vv_i32m1(h_vec, dropped, vl);
            vbool32_t adj_neg = __riscv_vmslt_vx_i32m1_b32(adjusted, 0, vl);
            adjusted = __riscv_vadd_vx_i32m1_m(adj_neg, adjusted, mod, vl);

            vint64m2_t prod = __riscv_vwmul_vx_i64m2(adjusted, base, vl);
            vint64m2_t add = __riscv_vsext_vf2_i64m2(vbottom, vl);
            vint64m2_t sum = __riscv_vadd_vv_i64m2(prod, add, vl);
            vint64m2_t rem = __riscv_vrem_vx_i64m2(sum, (int64_t)mod, vl);
            h_vec = __riscv_vnclip_wx_i32m1(rem, 0, 0, vl);

            __riscv_vse32_v_i32m1((int32_t *)(window_hashes + r * out_cols + c), h_vec, vl);
        }

        c += (int)vl;
    }

    return out_rows * out_cols;
}
