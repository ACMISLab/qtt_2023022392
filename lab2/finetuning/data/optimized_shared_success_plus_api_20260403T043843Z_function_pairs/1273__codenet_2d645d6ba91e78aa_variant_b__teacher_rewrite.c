/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1273
 * Dataset record id: teacher::codenet_2d645d6ba91e78aa_variant_b::grounded_direct_v1
 * sample_id: codenet_2d645d6ba91e78aa_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void neighborhood_competitive_max(const int *input, int rows, int cols, int radius, int *output) {
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int max1 = 0;
            int max2 = 0;
            int initialized = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int *row_ptr = input + rr * cols;
                for (int dc = -radius; dc <= radius; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = row_ptr[cc];
                    if (!initialized) {
                        max1 = v;
                        max2 = v;
                        initialized = 1;
                    } else if (v >= max1) {
                        max2 = max1;
                        max1 = v;
                    } else if (v > max2) {
                        max2 = v;
                    }
                }
            }

            int center = input[r * cols + c];
            output[r * cols + c] = (center == max1) ? max2 : max1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_competitive_max(const int *input, int rows, int cols, int radius, int *output)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    int vec_begin = radius;
    int vec_end = cols - radius;
    if (vec_begin < 0) {
        vec_begin = 0;
    }
    if (vec_begin > cols) {
        vec_begin = cols;
    }
    if (vec_end < 0) {
        vec_end = 0;
    }
    if (vec_end > cols) {
        vec_end = cols;
    }
    if (vec_begin > vec_end) {
        vec_begin = vec_end;
    }

    if (input == output) {
        vec_begin = 0;
        vec_end = 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (c >= vec_begin && c < vec_end) {
                continue;
            }

            int max1 = 0;
            int max2 = 0;
            int initialized = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int *row_ptr = input + rr * cols;
                for (int dc = -radius; dc <= radius; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = row_ptr[cc];
                    if (!initialized) {
                        max1 = v;
                        max2 = v;
                        initialized = 1;
                    } else if (v >= max1) {
                        max2 = max1;
                        max1 = v;
                    } else if (v > max2) {
                        max2 = v;
                    }
                }
            }

            int center = input[r * cols + c];
            output[r * cols + c] = (center == max1) ? max2 : max1;
        }

        int c = vec_begin;
        while (c < vec_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
            int rr_first = r - radius;
            if (rr_first < 0) {
                rr_first = 0;
            }
            int rr_last = r + radius;
            if (rr_last >= rows) {
                rr_last = rows - 1;
            }

            const int *row_ptr0 = input + rr_first * cols;
            vint32m1_t vmax1 = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr0 + c - radius), vl);
            vint32m1_t vmax2 = vmax1;

            for (int rr = rr_first; rr <= rr_last; ++rr) {
                const int *row_ptr = input + rr * cols;
                int dc_start = -radius;
                if (rr == rr_first) {
                    dc_start = -radius + 1;
                }
                for (int dc = dc_start; dc <= radius; ++dc) {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c + dc), vl);

                    vbool32_t ge_max1 = __riscv_vmsge_vv_i32m1_b32(v, vmax1, vl);
                    vbool32_t gt_max2 = __riscv_vmsgt_vv_i32m1_b32(v, vmax2, vl);

                    vint32m1_t new_max2 = __riscv_vmerge_vvm_i32m1(vmax2, v, gt_max2, vl);
                    new_max2 = __riscv_vmerge_vvm_i32m1(new_max2, vmax1, ge_max1, vl);
                    vmax2 = new_max2;
                    vmax1 = __riscv_vmerge_vvm_i32m1(vmax1, v, ge_max1, vl);
                }
            }

            vint32m1_t center_v = __riscv_vle32_v_i32m1((const int32_t *)(input + r * cols + c), vl);
            vbool32_t center_is_max = __riscv_vmseq_vv_i32m1_b32(center_v, vmax1, vl);
            vint32m1_t out_v = __riscv_vmerge_vvm_i32m1(vmax1, vmax2, center_is_max, vl);
            __riscv_vse32_v_i32m1((int32_t *)(output + r * cols + c), out_v, vl);

            c += (int)vl;
        }
    }
}
