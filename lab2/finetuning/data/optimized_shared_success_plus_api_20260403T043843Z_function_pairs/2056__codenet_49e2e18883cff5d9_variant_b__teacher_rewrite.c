/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2056
 * Dataset record id: teacher::codenet_49e2e18883cff5d9_variant_b::grounded_direct_v1
 * sample_id: codenet_49e2e18883cff5d9_variant_b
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
int compute_patch_hash_grid(const int *matrix, int rows, int cols,
                            int patch_h, int patch_w,
                            int base, int mod,
                            int *hash_grid) {
    if (matrix == 0 || hash_grid == 0) return 0;
    if (rows <= 0 || cols <= 0 || patch_h <= 0 || patch_w <= 0) return 0;
    if (patch_h > rows || patch_w > cols || base <= 0 || mod <= 1) return 0;

    int out_rows = rows - patch_h + 1;
    int out_cols = cols - patch_w + 1;

    for (int r0 = 0; r0 < out_rows; ++r0) {
        for (int c0 = 0; c0 < out_cols; ++c0) {
            int patch_hash = 0;
            for (int pr = 0; pr < patch_h; ++pr) {
                const int *row_ptr = matrix + (r0 + pr) * cols + c0;
                int row_hash = 0;
                for (int pc = 0; pc < patch_w; ++pc) {
                    int v = row_ptr[pc] % mod;
                    if (v < 0) v += mod;
                    row_hash = (int)(((long long)row_hash * base + v) % mod);
                }
                patch_hash = (int)(((long long)patch_hash * base + row_hash) % mod);
            }
            hash_grid[r0 * out_cols + c0] = patch_hash;
        }
    }

    return out_rows * out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_patch_hash_grid(const int *matrix, int rows, int cols, int patch_h, int patch_w, int base, int mod, int *hash_grid)
{
    if (matrix == 0 || hash_grid == 0) return 0;
    if (rows <= 0 || cols <= 0 || patch_h <= 0 || patch_w <= 0) return 0;
    if (patch_h > rows || patch_w > cols || base <= 0 || mod <= 1) return 0;

    int out_rows = rows - patch_h + 1;
    int out_cols = cols - patch_w + 1;

    for (int r0 = 0; r0 < out_rows; ++r0) {
        int c0 = 0;
        while (c0 < out_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_cols - c0));
            vint64m2_t patch_hash_v = __riscv_vmv_v_x_i64m2((int64_t)0, vl);

            for (int pr = 0; pr < patch_h; ++pr) {
                const int *row_ptr = matrix + (r0 + pr) * cols + c0;
                vint64m2_t row_hash_v = __riscv_vmv_v_x_i64m2((int64_t)0, vl);

                for (int pc = 0; pc < patch_w; ++pc) {
                    vint32m1_t v_in = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + pc), vl);

                    vint32m1_t v_mod = __riscv_vrem_vx_i32m1(v_in, mod, vl);
                    vbool32_t v_neg = __riscv_vmslt_vx_i32m1_b32(v_mod, 0, vl);
                    vint32m1_t v_fix = __riscv_vadd_vx_i32m1(v_mod, mod, vl);
                    v_mod = __riscv_vmerge_vvm_i32m1(v_mod, v_fix, v_neg, vl);
                    vint64m2_t v_mod64 = __riscv_vwadd_vx_i64m2(v_mod, 0, vl);

                    row_hash_v = __riscv_vmul_vx_i64m2(row_hash_v, (int64_t)base, vl);
                    row_hash_v = __riscv_vadd_vv_i64m2(row_hash_v, v_mod64, vl);
                    row_hash_v = __riscv_vrem_vx_i64m2(row_hash_v, (int64_t)mod, vl);
                }

                patch_hash_v = __riscv_vmul_vx_i64m2(patch_hash_v, (int64_t)base, vl);
                patch_hash_v = __riscv_vadd_vv_i64m2(patch_hash_v, row_hash_v, vl);
                patch_hash_v = __riscv_vrem_vx_i64m2(patch_hash_v, (int64_t)mod, vl);
            }

            vint32m1_t patch_hash_out = __riscv_vnsra_wx_i32m1(patch_hash_v, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(hash_grid + r0 * out_cols + c0), patch_hash_out, vl);
            c0 += (int)vl;
        }
    }

    return out_rows * out_cols;
}
