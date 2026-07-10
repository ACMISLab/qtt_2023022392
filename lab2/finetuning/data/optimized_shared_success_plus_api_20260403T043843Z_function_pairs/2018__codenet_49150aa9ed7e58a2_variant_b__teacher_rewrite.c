/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2018
 * Dataset record id: teacher::codenet_49150aa9ed7e58a2_variant_b::grounded_direct_v1
 * sample_id: codenet_49150aa9ed7e58a2_variant_b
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
void build_block_sum_pyramid(const int *matrix, int rows, int cols, int levels, long long *pyramid) {
    int l, r, c;
    int plane, total;

    if (matrix == 0 || pyramid == 0 || rows <= 0 || cols <= 0 || levels <= 0) {
        return;
    }

    plane = rows * cols;
    total = plane * levels;
    for (r = 0; r < total; ++r) {
        pyramid[r] = 0;
    }

    for (r = 0; r < rows; ++r) {
        int base = r * cols;
        for (c = 0; c < cols; ++c) {
            pyramid[base + c] = (long long)matrix[base + c];
        }
    }

    for (l = 1; l < levels; ++l) {
        int step = 1 << (l - 1);
        int span = step << 1;
        long long *prev = pyramid + (l - 1) * plane;
        long long *curr = pyramid + l * plane;

        if (span > rows || span > cols) {
            continue;
        }

        for (r = 0; r + span <= rows; ++r) {
            int row0 = r * cols;
            int row1 = (r + step) * cols;
            for (c = 0; c + span <= cols; ++c) {
                curr[row0 + c] = prev[row0 + c]
                               + prev[row0 + c + step]
                               + prev[row1 + c]
                               + prev[row1 + c + step];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_block_sum_pyramid(const int *matrix, int rows, int cols, int levels, long long *pyramid)
{
    if (matrix == 0 || pyramid == 0 || rows <= 0 || cols <= 0 || levels <= 0) {
        return;
    }

    const int plane = rows * cols;
    const int total = plane * levels;

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(total - i));
        vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)pyramid + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i < plane; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(plane - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)matrix + i, vl);
        vint64m2_t w = __riscv_vsext_vf2_i64m2(v, vl);
        __riscv_vse64_v_i64m2((int64_t *)pyramid + i, w, vl);
        i += (int)vl;
    }

    const int64_t *pyramid64 = (const int64_t *)pyramid;

    for (int l = 1; l < levels; ++l) {
        const int step = 1 << (l - 1);
        const int span = step << 1;

        if (span > rows || span > cols) {
            continue;
        }

        const int64_t *prev64 = pyramid64 + (ptrdiff_t)(l - 1) * (ptrdiff_t)plane;
        int64_t *curr64 = (int64_t *)pyramid + (ptrdiff_t)l * (ptrdiff_t)plane;

        for (int r = 0; r + span <= rows; ++r) {
            const int row0 = r * cols;
            const int row1 = (r + step) * cols;
            const int valid_cols = cols - span + 1;

            for (int c = 0; c < valid_cols; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(valid_cols - c));
                const vint64m1_t v00 = __riscv_vle64_v_i64m1(prev64 + row0 + c, vl);
                const vint64m1_t v01 = __riscv_vle64_v_i64m1(prev64 + row0 + c + step, vl);
                const vint64m1_t v10 = __riscv_vle64_v_i64m1(prev64 + row1 + c, vl);
                const vint64m1_t v11 = __riscv_vle64_v_i64m1(prev64 + row1 + c + step, vl);

                const vint64m1_t s0 = __riscv_vadd_vv_i64m1(v00, v01, vl);
                const vint64m1_t s1 = __riscv_vadd_vv_i64m1(v10, v11, vl);
                const vint64m1_t sum = __riscv_vadd_vv_i64m1(s0, s1, vl);

                __riscv_vse64_v_i64m1(curr64 + row0 + c, sum, vl);
                c += (int)vl;
            }
        }
    }
}
