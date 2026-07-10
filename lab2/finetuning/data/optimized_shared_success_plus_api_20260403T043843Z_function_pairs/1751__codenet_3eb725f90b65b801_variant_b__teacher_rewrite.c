/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1751
 * Dataset record id: teacher::codenet_3eb725f90b65b801_variant_b::grounded_direct_v1
 * sample_id: codenet_3eb725f90b65b801_variant_b
 * split: train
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
int catalog_unique_blocks(
    int rows,
    int cols,
    const int matrix[rows][cols],
    int block_h,
    int block_w,
    int max_groups,
    int group_blocks[max_groups][64],
    int group_counts[max_groups],
    int group_energy[max_groups]
) {
    int r, c, g, dr, dc;
    int groups = 0;
    int area = block_h * block_w;

    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || max_groups <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols || area > 64) {
        return 0;
    }

    for (g = 0; g < max_groups; ++g) {
        group_counts[g] = 0;
        group_energy[g] = 0;
    }

    for (r = 0; r <= rows - block_h; ++r) {
        for (c = 0; c <= cols - block_w; ++c) {
            int hit = -1;

            for (g = 0; g < groups; ++g) {
                int same = 1;
                for (dr = 0; dr < block_h && same; ++dr) {
                    const int *row_ptr = matrix[r + dr] + c;
                    int base = dr * block_w;
                    for (dc = 0; dc < block_w; ++dc) {
                        if (group_blocks[g][base + dc] != row_ptr[dc]) {
                            same = 0;
                            break;
                        }
                    }
                }
                if (same) {
                    hit = g;
                    break;
                }
            }

            if (hit >= 0) {
                group_counts[hit] += 1;
                for (dr = 0; dr < block_h; ++dr) {
                    const int *row_ptr = matrix[r + dr] + c;
                    for (dc = 0; dc < block_w; ++dc) {
                        group_energy[hit] += row_ptr[dc];
                    }
                }
            } else if (groups < max_groups) {
                int energy = 0;
                for (dr = 0; dr < block_h; ++dr) {
                    const int *row_ptr = matrix[r + dr] + c;
                    int base = dr * block_w;
                    for (dc = 0; dc < block_w; ++dc) {
                        int v = row_ptr[dc];
                        group_blocks[groups][base + dc] = v;
                        energy += v;
                    }
                }
                group_counts[groups] = 1;
                group_energy[groups] = energy;
                groups += 1;
            }
        }
    }

    return groups;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int catalog_unique_blocks(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w, int max_groups, int group_blocks[max_groups][64], int group_counts[max_groups], int group_energy[max_groups])
{
    int r, c, g, dr, dc;
    int groups = 0;
    int area = block_h * block_w;

    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || max_groups <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols || area > 64) {
        return 0;
    }

    {
        int idx = 0;
        while (idx < max_groups) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max_groups - idx));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(group_counts + idx), vzero, vl);
            __riscv_vse32_v_i32m1((int32_t *)(group_energy + idx), vzero, vl);
            idx += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    int32_t red_buf[1];

    for (r = 0; r <= rows - block_h; ++r) {
        for (c = 0; c <= cols - block_w; ++c) {
            int hit = -1;

            for (g = 0; g < groups; ++g) {
                int same = 1;
                for (dr = 0; dr < block_h && same; ++dr) {
                    const int *row_ptr = matrix[r + dr] + c;
                    int base = dr * block_w;
                    for (dc = 0; dc < block_w; ++dc) {
                        if (group_blocks[g][base + dc] != row_ptr[dc]) {
                            same = 0;
                            break;
                        }
                    }
                }
                if (same) {
                    hit = g;
                    break;
                }
            }

            if (hit >= 0) {
                group_counts[hit] += 1;
                for (dr = 0; dr < block_h; ++dr) {
                    const int32_t *row_ptr = (const int32_t *)(matrix[r + dr] + c);
                    vint32m1_t vacc = vzero_max;
                    int rem = block_w;
                    int off = 0;
                    while (rem > 0) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                        vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + off, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                        off += (int)vl;
                        rem -= (int)vl;
                    }
                    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
                    __riscv_vse32_v_i32m1(red_buf, vsum, vl1);
                    group_energy[hit] += red_buf[0];
                }
            } else if (groups < max_groups) {
                int energy = 0;
                for (dr = 0; dr < block_h; ++dr) {
                    const int32_t *row_ptr = (const int32_t *)(matrix[r + dr] + c);
                    int32_t *dst_ptr = (int32_t *)(group_blocks[groups] + dr * block_w);
                    vint32m1_t vacc = vzero_max;
                    int rem = block_w;
                    int off = 0;
                    while (rem > 0) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                        vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + off, vl);
                        __riscv_vse32_v_i32m1(dst_ptr + off, v, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                        off += (int)vl;
                        rem -= (int)vl;
                    }
                    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
                    __riscv_vse32_v_i32m1(red_buf, vsum, vl1);
                    energy += red_buf[0];
                }
                group_counts[groups] = 1;
                group_energy[groups] = energy;
                groups += 1;
            }
        }
    }

    return groups;
}
