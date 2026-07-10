/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1754
 * Dataset record id: teacher::codenet_3ece9461f7b88610_variant_b::grounded_direct_v1
 * sample_id: codenet_3ece9461f7b88610_variant_b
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
int choose_row_split_min_avg_gap(const int *grid, int rows, int cols) {
    if (grid == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    long long total_sum = 0;
    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = grid + r * cols;
        for (int c = 0; c < cols; ++c) {
            total_sum += row_ptr[c];
        }
    }

    long long upper_sum = 0;
    long long best_gap = -1;
    int best_split_row = 0;

    for (int split = 0; split < rows; ++split) {
        const int *row_ptr = grid + split * cols;
        for (int c = 0; c < cols; ++c) {
            upper_sum += row_ptr[c];
        }

        long long upper_count = (long long)(split + 1) * cols;
        long long lower_count = (long long)(rows - split - 1) * cols;

        long long upper_avg = upper_sum / upper_count;
        long long lower_avg = (lower_count > 0) ? (total_sum - upper_sum) / lower_count : 0;

        long long gap = upper_avg - lower_avg;
        if (gap < 0) {
            gap = -gap;
        }

        if (best_gap < 0 || gap < best_gap) {
            best_gap = gap;
            best_split_row = split;
        }
    }

    return best_split_row;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_row_split_min_avg_gap(const int *grid, int rows, int cols) {
    if (grid == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    long long total_sum = 0;

    for (int r = 0; r < rows; ++r) {
        const int32_t *row_ptr = (const int32_t *)(grid + r * cols);
        const size_t n = (size_t)cols;
        const size_t vlmax = __riscv_vsetvl_e32m1(n);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        size_t c = 0;
        while (c < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - c);
            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vint64m2_t w = __riscv_vsext_vf2_i64m2(v, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);
            c += vl;
        }

        vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vlmax);
        long row_sum = 0;
        __riscv_vse64_v_i64m1(&row_sum, red, __riscv_vsetvl_e64m1(1));
        total_sum += (long long)row_sum;
    }

    long long upper_sum = 0;
    long long best_gap = -1;
    int best_split_row = 0;

    for (int split = 0; split < rows; ++split) {
        const int32_t *row_ptr = (const int32_t *)(grid + split * cols);
        const size_t n = (size_t)cols;
        const size_t vlmax = __riscv_vsetvl_e32m1(n);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        size_t c = 0;
        while (c < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - c);
            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            vint64m2_t w = __riscv_vsext_vf2_i64m2(v, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);
            c += vl;
        }

        vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vlmax);
        long row_sum = 0;
        __riscv_vse64_v_i64m1(&row_sum, red, __riscv_vsetvl_e64m1(1));
        upper_sum += (long long)row_sum;

        long long upper_count = (long long)(split + 1) * (long long)cols;
        long long lower_count = (long long)(rows - split - 1) * (long long)cols;

        long long upper_avg = upper_sum / upper_count;
        long long lower_avg = (lower_count > 0) ? (total_sum - upper_sum) / lower_count : 0;

        long long gap = upper_avg - lower_avg;
        if (gap < 0) {
            gap = -gap;
        }

        if (best_gap < 0 || gap < best_gap) {
            best_gap = gap;
            best_split_row = split;
        }
    }

    return best_split_row;
}
