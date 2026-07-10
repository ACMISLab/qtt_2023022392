/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0537
 * Dataset record id: teacher::codenet_11753d59a47266bb_variant_b::grounded_direct_v1
 * sample_id: codenet_11753d59a47266bb_variant_b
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
void reverse_columns_with_neighbor_avg(int rows, int cols, const float src[rows][cols], float dst[rows][cols]) {
    int r = 0;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int mc = cols - 1 - c;
            float sum = 0.0f;
            int count = 0;
            int rr = r - 1;

            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = mc - 1;
                    while (cc <= mc + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += src[rr][cc];
                            count++;
                        }
                        cc++;
                    }
                }
                rr++;
            }

            dst[r][c] = sum / (float)count;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_columns_with_neighbor_avg(int rows, int cols, const float src[rows][cols], float dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    float tmp[cols];

    for (int r = 0; r < rows; ++r) {
        int row_start = (r > 0) ? (r - 1) : r;
        int row_end = (r + 1 < rows) ? (r + 1) : r;
        int row_count = row_end - row_start + 1;

        if (cols == 1) {
            float sum = 0.0f;
            for (int rr = row_start; rr <= row_end; ++rr) {
                sum += src[rr][0];
            }
            tmp[0] = sum / (float)row_count;
        } else {
            float sum_left = 0.0f;
            float sum_right = 0.0f;
            for (int rr = row_start; rr <= row_end; ++rr) {
                sum_left += src[rr][0] + src[rr][1];
                sum_right += src[rr][cols - 2] + src[rr][cols - 1];
            }
            tmp[0] = sum_left / (float)(row_count * 2);
            tmp[cols - 1] = sum_right / (float)(row_count * 2);

            int k = 1;
            int interior_end = cols - 1;
            float inv_count = 1.0f / (float)(row_count * 3);

            while (k < interior_end) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(interior_end - k));

                vfloat32m1_t left = __riscv_vle32_v_f32m1(&src[row_start][k - 1], vl);
                vfloat32m1_t mid = __riscv_vle32_v_f32m1(&src[row_start][k], vl);
                vfloat32m1_t right = __riscv_vle32_v_f32m1(&src[row_start][k + 1], vl);

                vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(left, mid, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, right, vl);

                for (int rr = row_start + 1; rr <= row_end; ++rr) {
                    vfloat32m1_t l = __riscv_vle32_v_f32m1(&src[rr][k - 1], vl);
                    vfloat32m1_t m = __riscv_vle32_v_f32m1(&src[rr][k], vl);
                    vfloat32m1_t rt = __riscv_vle32_v_f32m1(&src[rr][k + 1], vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, l, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, m, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, rt, vl);
                }

                vfloat32m1_t avg = __riscv_vfmul_vf_f32m1(sum, inv_count, vl);
                __riscv_vse32_v_f32m1(&tmp[k], avg, vl);

                k += (int)vl;
            }
        }

        int c = 0;
        ptrdiff_t byte_stride = -((ptrdiff_t)sizeof(float));
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vrev = __riscv_vlse32_v_f32m1(&tmp[cols - 1 - c], byte_stride, vl);
            __riscv_vse32_v_f32m1(&dst[r][c], vrev, vl);
            c += (int)vl;
        }
    }
}
