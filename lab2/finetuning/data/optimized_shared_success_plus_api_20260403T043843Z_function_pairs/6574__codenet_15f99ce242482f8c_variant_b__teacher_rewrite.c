/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6574
 * Dataset record id: teacher::codenet_15f99ce242482f8c_variant_b::typed_lane_retry_v1
 * sample_id: codenet_15f99ce242482f8c_variant_b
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
void stair_neighborhood_accumulate(int rows, int cols, const int pivot[rows], const float src[rows][cols], float dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int start = 0;
        if (r > 0) {
            start = pivot[r - 1] + 1;
        }
        if (start < 0) {
            start = 0;
        }
        if (start > cols) {
            start = cols;
        }

        float *drow = dst[r];
        for (int c = 0; c < start; ++c) {
            drow[c] = 0.0f;
        }

        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        for (int c = start; c < cols; ++c) {
            float sum = 0.0f;
            for (int rr = r0; rr <= r1; ++rr) {
                const float *srow = src[rr];
                int c0 = c - 1;
                int c1 = c + 1;

                if (c0 < start) {
                    c0 = start;
                }
                if (c0 < 0) {
                    c0 = 0;
                }
                if (c1 >= cols) {
                    c1 = cols - 1;
                }

                for (int cc = c0; cc <= c1; ++cc) {
                    sum += srow[cc];
                }
            }
            drow[c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void stair_neighborhood_accumulate(int rows, int cols, const int pivot[rows], const float src[rows][cols], float dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int start = 0;
        if (r > 0) {
            start = pivot[r - 1] + 1;
        }
        if (start < 0) {
            start = 0;
        }
        if (start > cols) {
            start = cols;
        }

        float *drow = dst[r];
        {
            int c = 0;
            while (c < start) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(start - c));
                __riscv_vse32_v_f32m1(&drow[c], __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
                c += (int)vl;
            }
        }

        if (start >= cols) {
            continue;
        }

        const float *row_mid = src[r];
        const float *row_up = (r > 0) ? src[r - 1] : (const float *)0;
        const float *row_down = (r + 1 < rows) ? src[r + 1] : (const float *)0;

        {
            float sum = row_mid[start];
            if (start + 1 < cols) {
                sum += row_mid[start + 1];
            }
            if (row_up) {
                sum += row_up[start];
                if (start + 1 < cols) {
                    sum += row_up[start + 1];
                }
            }
            if (row_down) {
                sum += row_down[start];
                if (start + 1 < cols) {
                    sum += row_down[start + 1];
                }
            }
            drow[start] = sum;
        }

        int vc = start + 1;
        int vec_end = cols - 1;
        while (vc < vec_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - vc));
            vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0f, vl);

            if (row_up) {
                vfloat32m1_t left = __riscv_vle32_v_f32m1(&row_up[vc - 1], vl);
                vfloat32m1_t mid = __riscv_vle32_v_f32m1(&row_up[vc], vl);
                vfloat32m1_t right = __riscv_vle32_v_f32m1(&row_up[vc + 1], vl);
                vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(left, mid, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, right, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, sum, vl);
            }

            {
                vfloat32m1_t left = __riscv_vle32_v_f32m1(&row_mid[vc - 1], vl);
                vfloat32m1_t mid = __riscv_vle32_v_f32m1(&row_mid[vc], vl);
                vfloat32m1_t right = __riscv_vle32_v_f32m1(&row_mid[vc + 1], vl);
                vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(left, mid, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, right, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, sum, vl);
            }

            if (row_down) {
                vfloat32m1_t left = __riscv_vle32_v_f32m1(&row_down[vc - 1], vl);
                vfloat32m1_t mid = __riscv_vle32_v_f32m1(&row_down[vc], vl);
                vfloat32m1_t right = __riscv_vle32_v_f32m1(&row_down[vc + 1], vl);
                vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(left, mid, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, right, vl);
                acc = __riscv_vfadd_vv_f32m1(acc, sum, vl);
            }

            __riscv_vse32_v_f32m1(&drow[vc], acc, vl);
            vc += (int)vl;
        }

        if (start < cols - 1) {
            int last = cols - 1;
            float sum = row_mid[last - 1] + row_mid[last];
            if (row_up) {
                sum += row_up[last - 1] + row_up[last];
            }
            if (row_down) {
                sum += row_down[last - 1] + row_down[last];
            }
            drow[last] = sum;
        }
    }
}
