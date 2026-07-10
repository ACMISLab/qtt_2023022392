/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2235
 * Dataset record id: teacher::codenet_50c7950c4c5443d5_variant_b::grounded_direct_v1
 * sample_id: codenet_50c7950c4c5443d5_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void build_power_block_sums(const int *matrix, int rows, int cols, int max_level, int *log_table, long long *st) {
    if (matrix == 0 || log_table == 0 || st == 0 || rows <= 0 || cols <= 0 || max_level < 0) {
        return;
    }

    int limit = rows > cols ? rows : cols;
    log_table[0] = -1;
    for (int i = 0; i < limit; ++i) {
        log_table[i + 1] = log_table[i] + ((i & (i + 1)) == 0);
    }

    int plane = rows * cols;
    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            st[base + c] = (long long)matrix[base + c];
        }
    }

    for (int level = 1; level <= max_level && level < 30; ++level) {
        int block = 1 << level;
        if (block > rows || block > cols) {
            break;
        }

        int half = block >> 1;
        long long *cur = st + level * plane;
        const long long *prev = st + (level - 1) * plane;

        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                cur[row_base + c] = 0;
            }
        }

        for (int r = 0; r + block <= rows; ++r) {
            int top = r * cols;
            int bottom = (r + half) * cols;
            for (int c = 0; c + block <= cols; ++c) {
                cur[top + c] =
                    prev[top + c] +
                    prev[top + c + half] +
                    prev[bottom + c] +
                    prev[bottom + c + half];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_power_block_sums(const int *matrix, int rows, int cols, int max_level, int *log_table, long long *st)
{
    if (matrix == 0 || log_table == 0 || st == 0 || rows <= 0 || cols <= 0 || max_level < 0) {
        return;
    }

    int limit = rows > cols ? rows : cols;
    log_table[0] = -1;
    for (int i = 0; i < limit; ++i) {
        log_table[i + 1] = log_table[i] + ((i & (i + 1)) == 0);
    }

    int plane = rows * cols;
    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base + c), vl);
            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
            __riscv_vse64_v_i64m2((int64_t *)(st + base + c), v64, vl);
            c += (int)vl;
        }
    }

    for (int level = 1; level <= max_level && level < 30; ++level) {
        int block = 1 << level;
        if (block > rows || block > cols) {
            break;
        }

        int half = block >> 1;
        long long *cur = st + level * plane;
        const long long *prev = st + (level - 1) * plane;

        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1((int64_t *)(cur + row_base + c), vzero, vl);
                c += (int)vl;
            }
        }

        int valid_cols = cols - block + 1;
        for (int r = 0; r + block <= rows; ++r) {
            int top = r * cols;
            int bottom = (r + half) * cols;
            int c = 0;
            while (c < valid_cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(valid_cols - c));
                vint64m1_t v0 = __riscv_vle64_v_i64m1((const int64_t *)(prev + top + c), vl);
                vint64m1_t v1 = __riscv_vle64_v_i64m1((const int64_t *)(prev + top + c + half), vl);
                vint64m1_t v2 = __riscv_vle64_v_i64m1((const int64_t *)(prev + bottom + c), vl);
                vint64m1_t v3 = __riscv_vle64_v_i64m1((const int64_t *)(prev + bottom + c + half), vl);

                vint64m1_t sum = __riscv_vadd_vv_i64m1(v0, v1, vl);
                sum = __riscv_vadd_vv_i64m1(sum, v2, vl);
                sum = __riscv_vadd_vv_i64m1(sum, v3, vl);

                __riscv_vse64_v_i64m1((int64_t *)(cur + top + c), sum, vl);
                c += (int)vl;
            }
        }
    }
}
