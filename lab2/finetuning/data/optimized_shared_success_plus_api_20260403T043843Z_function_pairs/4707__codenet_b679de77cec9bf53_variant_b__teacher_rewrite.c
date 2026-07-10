/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4707
 * Dataset record id: teacher::codenet_b679de77cec9bf53_variant_b::grounded_direct_v1
 * sample_id: codenet_b679de77cec9bf53_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void filter_periodic_neighborhood(int rows, int cols, const float *grid, unsigned char *mask) {
    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        mask[idx] = 1;
    }

    if (total > 0) {
        mask[0] = 0;
    }
    if (total > 1) {
        mask[1] = 0;
    }

    int limit = rows < cols ? rows : cols;
    for (int step = 2; step * step < limit; ++step) {
        for (int r = step; r < rows; r += step) {
            for (int c = step; c < cols; c += step) {
                float sum = 0.0f;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                            continue;
                        }
                        sum += grid[nr * cols + nc];
                        ++count;
                    }
                }

                if (count > 0) {
                    int center = r * cols + c;
                    float avg = sum / (float)count;
                    if (grid[center] <= avg) {
                        mask[center] = 0;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void filter_periodic_neighborhood(int rows, int cols, const float *grid, unsigned char *mask)
{
    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        mask[idx] = 1;
    }

    if (total > 0) {
        mask[0] = 0;
    }
    if (total > 1) {
        mask[1] = 0;
    }

    int limit = rows < cols ? rows : cols;
    for (int step = 2; step * step < limit; ++step) {
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(float);

        for (int r = step; r < rows; r += step) {
            int vec_cols = 0;

            if (r > 0 && r + 1 < rows && step <= cols - 2) {
                int interior_count = ((cols - 2 - step) / step) + 1;
                int processed = 0;

                while (processed < interior_count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_count - processed));
                    int c0 = step + processed * step;

                    const float *row_m1 = grid + (r - 1) * cols + c0;
                    const float *row_0  = grid + r * cols + c0;
                    const float *row_p1 = grid + (r + 1) * cols + c0;

                    vfloat32m1_t up_left    = __riscv_vlse32_v_f32m1(row_m1 - 1, byte_stride, vl);
                    vfloat32m1_t up         = __riscv_vlse32_v_f32m1(row_m1,     byte_stride, vl);
                    vfloat32m1_t up_right   = __riscv_vlse32_v_f32m1(row_m1 + 1, byte_stride, vl);
                    vfloat32m1_t left       = __riscv_vlse32_v_f32m1(row_0  - 1, byte_stride, vl);
                    vfloat32m1_t right      = __riscv_vlse32_v_f32m1(row_0  + 1, byte_stride, vl);
                    vfloat32m1_t down_left  = __riscv_vlse32_v_f32m1(row_p1 - 1, byte_stride, vl);
                    vfloat32m1_t down       = __riscv_vlse32_v_f32m1(row_p1,     byte_stride, vl);
                    vfloat32m1_t down_right = __riscv_vlse32_v_f32m1(row_p1 + 1, byte_stride, vl);

                    vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(up_left, up, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, up_right, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, left, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, right, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, down_left, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, down, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, down_right, vl);

                    vfloat32m1_t avg = __riscv_vfmul_vf_f32m1(sum, 0.125f, vl);
                    vfloat32m1_t center = __riscv_vlse32_v_f32m1(row_0, byte_stride, vl);
                    vbool32_t le = __riscv_vmfle_vv_f32m1_b32(center, avg, vl);
                    vuint8mf4_t zeros = __riscv_vmv_v_x_u8mf4(0, vl);
                    __riscv_vsse8_v_u8mf4_m(le, mask + r * cols + c0, (ptrdiff_t)step, zeros, vl);

                    processed += (int)vl;
                }

                vec_cols = step + interior_count * step;
            }

            for (int c = (vec_cols > 0 ? vec_cols : step); c < cols; c += step) {
                float sum = 0.0f;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                            continue;
                        }
                        sum += grid[nr * cols + nc];
                        ++count;
                    }
                }

                if (count > 0) {
                    int center = r * cols + c;
                    float avg = sum / (float)count;
                    if (grid[center] <= avg) {
                        mask[center] = 0;
                    }
                }
            }
        }
    }
}
