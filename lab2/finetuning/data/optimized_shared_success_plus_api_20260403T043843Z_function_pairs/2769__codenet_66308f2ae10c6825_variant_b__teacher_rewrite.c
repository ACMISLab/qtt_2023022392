/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2769
 * Dataset record id: teacher::codenet_66308f2ae10c6825_variant_b::grounded_direct_v1
 * sample_id: codenet_66308f2ae10c6825_variant_b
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
int build_stride_heatmap(int rows, int cols,
                         const float src[rows][cols],
                         float dst[rows][cols],
                         unsigned char mask[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r][c] = src[r][c];
        }
    }

    int pivots = 0;
    for (int r = 2; r < rows - 1; ++r) {
        for (int c = 2; c < cols - 1; ++c) {
            if (mask[r][c]) {
                ++pivots;

                float neigh = 0.0f;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        neigh += src[r + dr][c + dc];
                    }
                }
                dst[r][c] = neigh / 9.0f;

                for (int rr = r + r; rr < rows - 1; rr += r) {
                    for (int cc = c + c; cc < cols - 1; cc += c) {
                        float w = src[r][c] * 0.125f;
                        mask[rr][cc] = 0;
                        dst[rr][cc] += w * 2.0f;
                        dst[rr - 1][cc] += w;
                        dst[rr][cc - 1] += w;
                        dst[rr][cc + 1] += w;
                        dst[rr + 1][cc] += w;
                    }
                }
            }
        }
    }

    return pivots;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_heatmap(int rows, int cols, const float src[rows][cols], float dst[rows][cols],
                         unsigned char mask[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(&src[r][c], vl);
            __riscv_vse32_v_f32m1(&dst[r][c], v, vl);
            c += (int)vl;
        }
    }

    int pivots = 0;
    for (int r = 2; r < rows - 1; ++r) {
        for (int c = 2; c < cols - 1; ++c) {
            if (mask[r][c]) {
                ++pivots;

                float neigh = 0.0f;
                neigh += src[r - 1][c - 1];
                neigh += src[r - 1][c];
                neigh += src[r - 1][c + 1];
                neigh += src[r][c - 1];
                neigh += src[r][c];
                neigh += src[r][c + 1];
                neigh += src[r + 1][c - 1];
                neigh += src[r + 1][c];
                neigh += src[r + 1][c + 1];
                dst[r][c] = neigh / 9.0f;

                float w = src[r][c] * 0.125f;
                float w2 = w * 2.0f;

                ptrdiff_t dst_stride_bytes = (ptrdiff_t)c * (ptrdiff_t)sizeof(float);
                ptrdiff_t mask_stride_bytes = (ptrdiff_t)c * (ptrdiff_t)sizeof(uint8_t);

                for (int rr = r + r; rr < rows - 1; rr += r) {
                    int cc = c + c;
                    while (cc < cols - 1) {
                        int last = cols - 2;
                        int rem = (last - cc) / c + 1;
                        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

                        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
                        __riscv_vsse8_v_u8m1((uint8_t *)&mask[rr][cc], mask_stride_bytes, vz, vl);

                        vfloat32m1_t vcenter =
                            __riscv_vlse32_v_f32m1(&dst[rr][cc], dst_stride_bytes, vl);
                        vcenter = __riscv_vfadd_vf_f32m1(vcenter, w2, vl);
                        __riscv_vsse32_v_f32m1(&dst[rr][cc], dst_stride_bytes, vcenter, vl);

                        vfloat32m1_t vup =
                            __riscv_vlse32_v_f32m1(&dst[rr - 1][cc], dst_stride_bytes, vl);
                        vup = __riscv_vfadd_vf_f32m1(vup, w, vl);
                        __riscv_vsse32_v_f32m1(&dst[rr - 1][cc], dst_stride_bytes, vup, vl);

                        vfloat32m1_t vdown =
                            __riscv_vlse32_v_f32m1(&dst[rr + 1][cc], dst_stride_bytes, vl);
                        vdown = __riscv_vfadd_vf_f32m1(vdown, w, vl);
                        __riscv_vsse32_v_f32m1(&dst[rr + 1][cc], dst_stride_bytes, vdown, vl);

                        vfloat32m1_t vleft =
                            __riscv_vlse32_v_f32m1(&dst[rr][cc - 1], dst_stride_bytes, vl);
                        vleft = __riscv_vfadd_vf_f32m1(vleft, w, vl);
                        __riscv_vsse32_v_f32m1(&dst[rr][cc - 1], dst_stride_bytes, vleft, vl);

                        vfloat32m1_t vright =
                            __riscv_vlse32_v_f32m1(&dst[rr][cc + 1], dst_stride_bytes, vl);
                        vright = __riscv_vfadd_vf_f32m1(vright, w, vl);
                        __riscv_vsse32_v_f32m1(&dst[rr][cc + 1], dst_stride_bytes, vright, vl);

                        cc += (int)vl * c;
                    }
                }
            }
        }
    }

    return pivots;
}
