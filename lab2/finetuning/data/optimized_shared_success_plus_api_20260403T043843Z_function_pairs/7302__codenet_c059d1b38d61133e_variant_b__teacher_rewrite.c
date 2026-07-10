/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7302
 * Dataset record id: teacher::codenet_c059d1b38d61133e_variant_b::grounded_direct_v1
 * sample_id: codenet_c059d1b38d61133e_variant_b
 * split: test
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int sieve_like_neighborhood_accumulate(const int *grid, int rows, int cols, int *score_map, unsigned char *active_mask) {
    if (!grid || !score_map || !active_mask || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        score_map[idx] = 0;
        active_mask[idx] = (unsigned char)(grid[idx] > 0);
    }

    int pivot_count = 0;
    for (int k = 1; k < total; ++k) {
        if (active_mask[k]) {
            int r = k / cols;
            int c = k - r * cols;

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);

            int local_sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    local_sum += grid[base + cc];
                }
            }
            score_map[k] = local_sum;
            ++pivot_count;

            for (int m = k + k; m < total; m += k) {
                active_mask[m] = 0;
            }
        }
    }

    return pivot_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_like_neighborhood_accumulate(const int *grid, int rows, int cols, int *score_map, unsigned char *active_mask)
{
    if (!grid || !score_map || !active_mask || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m8((unsigned long)(total - idx));
        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(score_map + idx), vzero, vl);
        for (size_t t = 0; t < vl; ++t) {
            active_mask[idx + t] = (unsigned char)(grid[idx + t] > 0);
        }
        idx += (int)vl;
    }

    int pivot_count = 0;
    for (int k = 1; k < total; ++k) {
        if (active_mask[k]) {
            int r = k / cols;
            int c = k - r * cols;

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);

            int local_sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    local_sum += grid[base + cc];
                }
            }

            score_map[k] = local_sum;
            ++pivot_count;

            for (int m = k + k; m < total; m += k) {
                active_mask[m] = 0;
            }
        }
    }

    return pivot_count;
}
