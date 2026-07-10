/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6897
 * Dataset record id: teacher::codenet_7c1825940836a996_variant_b::grounded_direct_v1
 * sample_id: codenet_7c1825940836a996_variant_b
 * split: val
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
int find_key_block_sum(const int *matrix, int rows, int cols, int key, int radius, int *found_row, int *found_col, long long *sum_out)
{
    int r = 0;
    int c = cols - 1;

    if (!matrix || rows <= 0 || cols <= 0 || radius < 0 || !found_row || !found_col || !sum_out) {
        return -1;
    }

    while (r < rows && c >= 0) {
        int v = matrix[r * cols + c];
        if (v == key) {
            break;
        } else if (key > v) {
            r++;
        } else {
            c--;
        }
    }

    if (r >= rows || c < 0) {
        *found_row = -1;
        *found_col = -1;
        *sum_out = 0;
        return 0;
    }

    int r0 = r - radius;
    int r1 = r + radius;
    int c0 = c - radius;
    int c1 = c + radius;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    long long sum = 0;
    int rr = r0;
    while (rr <= r1) {
        const int *row_ptr = matrix + rr * cols;
        int cc = c0;
        while (cc <= c1) {
            sum += row_ptr[cc];
            cc++;
        }
        rr++;
    }

    *found_row = r;
    *found_col = c;
    *sum_out = sum;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_key_block_sum(const int *matrix, int rows, int cols, int key, int radius,
                       int *found_row, int *found_col, long long *sum_out)
{
    int r = 0;
    int c = cols - 1;

    if (!matrix || rows <= 0 || cols <= 0 || radius < 0 || !found_row ||
        !found_col || !sum_out) {
        return -1;
    }

    while (r < rows && c >= 0) {
        int v = matrix[r * cols + c];
        if (v == key) {
            break;
        } else if (key > v) {
            r++;
        } else {
            c--;
        }
    }

    if (r >= rows || c < 0) {
        *found_row = -1;
        *found_col = -1;
        *sum_out = 0;
        return 0;
    }

    int r0 = r - radius;
    int r1 = r + radius;
    int c0 = c - radius;
    int c1 = c + radius;

    if (r0 < 0)
        r0 = 0;
    if (c0 < 0)
        c0 = 0;
    if (r1 >= rows)
        r1 = rows - 1;
    if (c1 >= cols)
        c1 = cols - 1;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int rr = r0; rr <= r1; ++rr) {
        const int *p = matrix + rr * cols + c0;
        int rem = c1 - c0 + 1;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
            p += vl;
            rem -= (int)vl;
        }
    }

    size_t vlr = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, vlr);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v0, vlr);
    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

    *found_row = r;
    *found_col = c;
    *sum_out = sum;
    return 1;
}
