/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4019
 * Dataset record id: teacher::codenet_9ae8241b12f94ad5_variant_b::grounded_direct_v1
 * sample_id: codenet_9ae8241b12f94ad5_variant_b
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
int top_half_neighborhood_balance(const int *grid, int rows, int cols, int threshold) {
    if (grid == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int half_count = 0;
    int total_count = 0;
    int total_cells = rows * cols;
    int half_mark = total_cells / 2;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int neighborhood_sum = grid[idx];

            if (r > 0) {
                neighborhood_sum += grid[(r - 1) * cols + c];
            }
            if (r + 1 < rows) {
                neighborhood_sum += grid[(r + 1) * cols + c];
            }
            if (c > 0) {
                neighborhood_sum += grid[r * cols + (c - 1)];
            }
            if (c + 1 < cols) {
                neighborhood_sum += grid[r * cols + (c + 1)];
            }

            if (neighborhood_sum >= threshold) {
                total_count++;
            }

            if (idx + 1 == half_mark) {
                half_count = total_count;
            }
        }
    }

    return (2 * half_count == total_count) ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int top_half_neighborhood_balance(const int *grid, int rows, int cols, int threshold)
{
    if (grid == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_cells = rows * cols;
    int half_mark = total_cells / 2;

    int scalar_total = 0;
    int scalar_half = 0;

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vacc_total = vzero;
    vint32m1_t vacc_half = vzero;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        const int *row = grid + row_base;

        int sum0 = row[0];
        if (r > 0) {
            sum0 += row[-cols];
        }
        if (r + 1 < rows) {
            sum0 += row[cols];
        }
        if (cols > 1) {
            sum0 += row[1];
        }
        if (sum0 >= threshold) {
            scalar_total++;
            if (row_base < half_mark) {
                scalar_half++;
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int idx_last = row_base + c;
            int neighborhood_sum = row[c];
            if (r > 0) {
                neighborhood_sum += row[-cols + c];
            }
            if (r + 1 < rows) {
                neighborhood_sum += row[cols + c];
            }
            neighborhood_sum += row[c - 1];
            if (neighborhood_sum >= threshold) {
                scalar_total++;
                if (idx_last < half_mark) {
                    scalar_half++;
                }
            }
        }

        if (cols <= 2) {
            continue;
        }

        int has_up = r > 0;
        int has_down = (r + 1) < rows;
        const int32_t *row32 = (const int32_t *)row;
        const int32_t *up32 = (const int32_t *)(row - cols);
        const int32_t *down32 = (const int32_t *)(row + cols);

        for (int c = 1; c < cols - 1; c += (int)vl) {
            int rem = (cols - 1) - c;
            vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

            vint32m1_t vcenter = __riscv_vle32_v_i32m1_m(active, row32 + c, vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1_m(active, row32 + c - 1, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1_m(active, row32 + c + 1, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

            if (has_up) {
                vint32m1_t vup = __riscv_vle32_v_i32m1_m(active, up32 + c, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
            }
            if (has_down) {
                vint32m1_t vdown = __riscv_vle32_v_i32m1_m(active, down32 + c, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
            }

            vbool32_t hits = __riscv_vmsge_vx_i32m1_b32(vsum, threshold, vl);
            hits = __riscv_vmand_mm_b32(hits, active, vl);
            vint32m1_t vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, hits, vl);
            vacc_total = __riscv_vadd_vv_i32m1(vacc_total, vcnt, vl);

            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(row_base + c), vl);
            vbool32_t in_first = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)half_mark, vl);
            vbool32_t half_hits = __riscv_vmand_mm_b32(hits, in_first, vl);
            vint32m1_t vcnt_half = __riscv_vmerge_vvm_i32m1(vzero, vone, half_hits, vl);
            vacc_half = __riscv_vadd_vv_i32m1(vacc_half, vcnt_half, vl);
        }
    }

    vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vacc_total, vzero, vl);
    int total_count = __riscv_vmv_x_s_i32m1_i32(vtot) + scalar_total;
    vint32m1_t vhalf = __riscv_vredsum_vs_i32m1_i32m1(vacc_half, vzero, vl);
    int half_count = __riscv_vmv_x_s_i32m1_i32(vhalf) + scalar_half;
    return (2 * half_count == total_count) ? 1 : 0;
}
