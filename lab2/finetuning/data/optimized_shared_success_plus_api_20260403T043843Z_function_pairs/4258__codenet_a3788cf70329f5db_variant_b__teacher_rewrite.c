/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4258
 * Dataset record id: teacher::codenet_a3788cf70329f5db_variant_b::grounded_direct_v1
 * sample_id: codenet_a3788cf70329f5db_variant_b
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
int matrix_has_same_2x2_signature(const int *mat1, const int *mat2, int rows, int cols, int stride) {
    if (!mat1 || !mat2 || rows < 2 || cols < 2 || stride < cols) {
        return 0;
    }

    int block_count = (rows - 1) * (cols - 1);
    if (block_count <= 0) {
        return 0;
    }

    long long sig1[block_count];
    long long sig2[block_count];

    int k = 0;
    for (int r = 0; r < rows - 1; ++r) {
        int row0 = r * stride;
        int row1 = row0 + stride;
        for (int c = 0; c < cols - 1; ++c) {
            sig1[k] = (long long)mat1[row0 + c] + mat1[row0 + c + 1]
                    + (long long)mat1[row1 + c] + mat1[row1 + c + 1];
            sig2[k] = (long long)mat2[row0 + c] + mat2[row0 + c + 1]
                    + (long long)mat2[row1 + c] + mat2[row1 + c + 1];
            ++k;
        }
    }

    for (int i = 1; i < block_count; ++i) {
        long long key = sig1[i];
        int j = i - 1;
        while (j >= 0 && sig1[j] > key) {
            sig1[j + 1] = sig1[j];
            --j;
        }
        sig1[j + 1] = key;
    }

    for (int i = 1; i < block_count; ++i) {
        long long key = sig2[i];
        int j = i - 1;
        while (j >= 0 && sig2[j] > key) {
            sig2[j + 1] = sig2[j];
            --j;
        }
        sig2[j + 1] = key;
    }

    for (int i = 0; i < block_count; ++i) {
        if (sig1[i] != sig2[i]) {
            return 0;
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_has_same_2x2_signature(const int *mat1, const int *mat2, int rows, int cols, int stride)
{
    if (!mat1 || !mat2 || rows < 2 || cols < 2 || stride < cols) {
        return 0;
    }

    int block_count = (rows - 1) * (cols - 1);
    if (block_count <= 0) {
        return 0;
    }

    long long sig1[block_count];
    long long sig2[block_count];

    int k = 0;
    for (int r = 0; r < rows - 1; ++r) {
        int row0 = r * stride;
        int row1 = row0 + stride;
        int c = 0;
        int count = cols - 1;

        for (; c < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - c));

            vint32m1_t m1_r0_c0 = __riscv_vle32_v_i32m1(mat1 + row0 + c, vl);
            vint32m1_t m1_r0_c1 = __riscv_vle32_v_i32m1(mat1 + row0 + c + 1, vl);
            vint32m1_t m1_r1_c0 = __riscv_vle32_v_i32m1(mat1 + row1 + c, vl);
            vint32m1_t m1_r1_c1 = __riscv_vle32_v_i32m1(mat1 + row1 + c + 1, vl);

            vint32m1_t m2_r0_c0 = __riscv_vle32_v_i32m1(mat2 + row0 + c, vl);
            vint32m1_t m2_r0_c1 = __riscv_vle32_v_i32m1(mat2 + row0 + c + 1, vl);
            vint32m1_t m2_r1_c0 = __riscv_vle32_v_i32m1(mat2 + row1 + c, vl);
            vint32m1_t m2_r1_c1 = __riscv_vle32_v_i32m1(mat2 + row1 + c + 1, vl);

            vint64m2_t m1_sum_top = __riscv_vwadd_vv_i64m2(m1_r0_c0, m1_r0_c1, vl);
            vint64m2_t m1_sum_bot = __riscv_vwadd_vv_i64m2(m1_r1_c0, m1_r1_c1, vl);
            vint64m2_t m1_sum = __riscv_vadd_vv_i64m2(m1_sum_top, m1_sum_bot, vl);

            vint64m2_t m2_sum_top = __riscv_vwadd_vv_i64m2(m2_r0_c0, m2_r0_c1, vl);
            vint64m2_t m2_sum_bot = __riscv_vwadd_vv_i64m2(m2_r1_c0, m2_r1_c1, vl);
            vint64m2_t m2_sum = __riscv_vadd_vv_i64m2(m2_sum_top, m2_sum_bot, vl);

            __riscv_vse64_v_i64m2((int64_t *)(sig1 + k), m1_sum, vl);
            __riscv_vse64_v_i64m2((int64_t *)(sig2 + k), m2_sum, vl);

            c += (int)vl;
            k += (int)vl;
        }
    }

    for (int i = 1; i < block_count; ++i) {
        long long key = sig1[i];
        int j = i - 1;
        while (j >= 0 && sig1[j] > key) {
            sig1[j + 1] = sig1[j];
            --j;
        }
        sig1[j + 1] = key;
    }

    for (int i = 1; i < block_count; ++i) {
        long long key = sig2[i];
        int j = i - 1;
        while (j >= 0 && sig2[j] > key) {
            sig2[j + 1] = sig2[j];
            --j;
        }
        sig2[j + 1] = key;
    }

    for (int i = 0; i < block_count; ++i) {
        if (sig1[i] != sig2[i]) {
            return 0;
        }
    }

    return 1;
}
