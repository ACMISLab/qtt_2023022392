/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1168
 * Dataset record id: teacher::codenet_29a9131f5ca9f5d0_variant_b::grounded_direct_v1
 * sample_id: codenet_29a9131f5ca9f5d0_variant_b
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
long long find_min_and_weighted_neighborhood_sum(const int *x, int rows, int cols, int radius, int *out_i, int *out_j)
{
    if (rows <= 0 || cols <= 0 || x == 0) {
        if (out_i) *out_i = -1;
        if (out_j) *out_j = -1;
        return 0;
    }

    if (radius < 0) {
        radius = 0;
    }

    int best_i = 0;
    int best_j = 0;
    int best_val = x[0];

    for (int bi = 0; bi < rows; bi += 4) {
        int i_end = bi + 4;
        if (i_end > rows) i_end = rows;

        for (int bj = 0; bj < cols; bj += 4) {
            int j_end = bj + 4;
            if (j_end > cols) j_end = cols;

            for (int i = bi; i < i_end; ++i) {
                const int *row = x + (long long)i * cols;
                for (int j = bj; j < j_end; ++j) {
                    int v = row[j];
                    if (v < best_val) {
                        best_val = v;
                        best_i = i;
                        best_j = j;
                    }
                }
            }
        }
    }

    if (out_i) *out_i = best_i;
    if (out_j) *out_j = best_j;

    int r0 = best_i - radius;
    int r1 = best_i + radius;
    int c0 = best_j - radius;
    int c1 = best_j + radius;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    long long acc = 0;
    for (int i = r0; i <= r1; ++i) {
        const int *row = x + (long long)i * cols;
        int di = i - best_i;
        if (di < 0) di = -di;

        for (int j = c0; j <= c1; ++j) {
            int dj = j - best_j;
            if (dj < 0) dj = -dj;

            int weight = (radius + 1) - di - dj;
            if (weight > 0) {
                acc += (long long)row[j] * weight;
            }
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long find_min_and_weighted_neighborhood_sum(const int *x, int rows, int cols, int radius, int *out_i, int *out_j)
{
    if (rows <= 0 || cols <= 0 || x == 0) {
        if (out_i) *out_i = -1;
        if (out_j) *out_j = -1;
        return 0;
    }

    if (radius < 0) {
        radius = 0;
    }

    int best_i = 0;
    int best_j = 0;
    int best_val = x[0];

    for (int bi = 0; bi < rows; bi += 4) {
        int i_end = bi + 4;
        if (i_end > rows) i_end = rows;

        for (int bj = 0; bj < cols; bj += 4) {
            int j_end = bj + 4;
            if (j_end > cols) j_end = cols;

            for (int i = bi; i < i_end; ++i) {
                const int *row = x + (long long)i * cols;
                for (int j = bj; j < j_end; ++j) {
                    int v = row[j];
                    if (v < best_val) {
                        best_val = v;
                        best_i = i;
                        best_j = j;
                    }
                }
            }
        }
    }

    if (out_i) *out_i = best_i;
    if (out_j) *out_j = best_j;

    int r0 = best_i - radius;
    int r1 = best_i + radius;
    int c0 = best_j - radius;
    int c1 = best_j + radius;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    size_t vlmax = __riscv_vsetvl_e64m1(8);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int i = r0; i <= r1; ++i) {
        const int *row = x + (long long)i * cols;
        int di = i - best_i;
        if (di < 0) di = -di;

        int row_weight_base = (radius + 1) - di;
        if (row_weight_base <= 0) {
            continue;
        }

        int j = c0;
        while (j <= c1) {
            size_t req = (size_t)(c1 - j + 1);
            if (req > vlmax) req = vlmax;

            size_t vl = __riscv_vsetvl_e64m1(req);
            int64_t contrib_buf[8];

            for (size_t k = 0; k < vl; ++k) {
                int col = j + (int)k;
                int dj = col - best_j;
                if (dj < 0) dj = -dj;

                int weight = row_weight_base - dj;
                if (weight > 0) {
                    contrib_buf[k] = (int64_t)row[col] * (int64_t)weight;
                } else {
                    contrib_buf[k] = 0;
                }
            }

            vint64m1_t vcontrib = __riscv_vle64_v_i64m1(contrib_buf, vl);
            vacc = __riscv_vadd_vv_i64m1_tu(vacc, vacc, vcontrib, vl);

            j += (int)vl;
        }
    }

    vlmax = __riscv_vsetvl_e64m1(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);

    int64_t total = 0;
    __riscv_vse64_v_i64m1(&total, vred, 1);
    return (long long)total;
}
