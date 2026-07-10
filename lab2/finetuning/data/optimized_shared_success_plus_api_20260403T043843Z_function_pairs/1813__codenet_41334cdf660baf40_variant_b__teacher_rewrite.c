/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1813
 * Dataset record id: teacher::codenet_41334cdf660baf40_variant_b::grounded_direct_v1
 * sample_id: codenet_41334cdf660baf40_variant_b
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
void stable_bucket_rows_by_neighborhood(
    const int *matrix,
    int *output,
    int rows,
    int cols,
    int place,
    int range,
    int *freq,
    int *row_bucket)
{
    if (!matrix || !output || !freq || !row_bucket || rows <= 0 || cols <= 0 || range <= 0 || place == 0) {
        return;
    }

    for (int i = 0; i < range; ++i) {
        freq[i] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix + r * cols;
        long long acc = 0;

        if (cols == 1) {
            acc = row[0];
        } else {
            acc += row[0] + row[1];
            for (int c = 1; c < cols - 1; ++c) {
                acc += row[c - 1] + row[c] + row[c + 1];
            }
            acc += row[cols - 2] + row[cols - 1];
        }

        int bucket = (int)((acc / place) % range);
        if (bucket < 0) {
            bucket += range;
        }

        row_bucket[r] = bucket;
        freq[bucket] += 1;
    }

    for (int i = 1; i < range; ++i) {
        freq[i] += freq[i - 1];
    }

    for (int r = rows - 1; r >= 0; --r) {
        int bucket = row_bucket[r];
        int pos = --freq[bucket];
        const int *src_row = matrix + r * cols;
        int *dst_row = output + pos * cols;

        for (int c = 0; c < cols; ++c) {
            dst_row[c] = src_row[c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void stable_bucket_rows_by_neighborhood(const int *matrix, int *output, int rows, int cols, int place, int range, int *freq, int *row_bucket)
{
    if (!matrix || !output || !freq || !row_bucket || rows <= 0 || cols <= 0 || range <= 0 || place == 0) {
        return;
    }

    for (int i = 0; i < range; ++i) {
        freq[i] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix + r * cols;
        long long acc = 0;

        if (cols == 1) {
            acc = row[0];
        } else {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl);
                c += (int)vl;
            }

            vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vsum, v0, vlmax);
            long long sum = __riscv_vmv_x_s_i64m1_i64(vres);
            acc = 3LL * sum - row[0] - row[cols - 1];
        }

        int bucket = (int)((acc / place) % range);
        if (bucket < 0) {
            bucket += range;
        }

        row_bucket[r] = bucket;
        freq[bucket] += 1;
    }

    for (int i = 1; i < range; ++i) {
        freq[i] += freq[i - 1];
    }

    for (int r = rows - 1; r >= 0; --r) {
        int bucket = row_bucket[r];
        int pos = --freq[bucket];
        const int *src_row = matrix + r * cols;
        int *dst_row = output + pos * cols;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), v, vl);
            c += (int)vl;
        }
    }
}
