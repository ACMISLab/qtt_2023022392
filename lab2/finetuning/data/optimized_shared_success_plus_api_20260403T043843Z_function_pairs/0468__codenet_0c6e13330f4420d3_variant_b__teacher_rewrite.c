/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0468
 * Dataset record id: teacher::codenet_0c6e13330f4420d3_variant_b::grounded_direct_v1
 * sample_id: codenet_0c6e13330f4420d3_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int bucketed_local_energy(const float *mat, int rows, int cols, int block_h, int block_w, float *bucket_energy, int *bucket_count)
{
    int r, c, rr, cc, i;
    int bucket_rows, bucket_cols, nbuckets;

    if (mat == 0 || bucket_energy == 0 || bucket_count == 0) return 0;
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;

    bucket_rows = (rows + block_h - 1) / block_h;
    bucket_cols = (cols + block_w - 1) / block_w;
    nbuckets = bucket_rows * bucket_cols;

    for (i = 0; i < nbuckets; ++i) {
        bucket_energy[i] = 0.0f;
        bucket_count[i] = 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : 0;
            int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);
            int c0 = (c > 0) ? (c - 1) : 0;
            int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);
            float neighbor_sum = 0.0f;
            int neighbor_n = 0;
            int br = r / block_h;
            int bc = c / block_w;
            int bidx = br * bucket_cols + bc;
            float center = mat[r * cols + c];

            for (rr = r0; rr <= r1; ++rr) {
                const float *row_ptr = mat + rr * cols;
                for (cc = c0; cc <= c1; ++cc) {
                    neighbor_sum += row_ptr[cc];
                    ++neighbor_n;
                }
            }

            bucket_energy[bidx] += center * (neighbor_sum / (float)neighbor_n);
            bucket_count[bidx] += 1;
        }
    }

    for (i = 0; i < nbuckets; ++i) {
        if (bucket_count[i] > 0) {
            bucket_energy[i] /= (float)bucket_count[i];
        }
    }

    return nbuckets;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bucketed_local_energy(const float *mat, int rows, int cols, int block_h, int block_w, float *bucket_energy, int *bucket_count)
{
    int r, c, rr, i;
    int bucket_rows, bucket_cols, nbuckets;

    if (mat == 0 || bucket_energy == 0 || bucket_count == 0) return 0;
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;

    bucket_rows = (rows + block_h - 1) / block_h;
    bucket_cols = (cols + block_w - 1) / block_w;
    nbuckets = bucket_rows * bucket_cols;

    for (i = 0; i < nbuckets; ++i) {
        bucket_energy[i] = 0.0f;
        bucket_count[i] = 0;
    }

    {
        float zero = 0.0f;
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        vfloat32m1_t vzero = __riscv_vle32_v_f32m1(&zero, vl1);
        float red_buf[1];

        for (r = 0; r < rows; ++r) {
            int r0 = (r > 0) ? (r - 1) : 0;
            int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);
            int br = r / block_h;

            for (c = 0; c < cols; ++c) {
                int c0 = (c > 0) ? (c - 1) : 0;
                int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);
                float neighbor_sum = 0.0f;
                int neighbor_n = 0;
                int bc = c / block_w;
                int bidx = br * bucket_cols + bc;
                float center = mat[r * cols + c];

                for (rr = r0; rr <= r1; ++rr) {
                    const float *row_ptr = mat + rr * cols;
                    int span = c1 - c0 + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)span);
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr + c0, vl);
                    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(v, vzero, vl);
                    __riscv_vse32_v_f32m1(red_buf, vred, vl1);
                    neighbor_sum += red_buf[0];
                    neighbor_n += span;
                }

                bucket_energy[bidx] += center * (neighbor_sum / (float)neighbor_n);
                bucket_count[bidx] += 1;
            }
        }
    }

    for (i = 0; i < nbuckets; ++i) {
        if (bucket_count[i] > 0) {
            bucket_energy[i] /= (float)bucket_count[i];
        }
    }

    return nbuckets;
}
