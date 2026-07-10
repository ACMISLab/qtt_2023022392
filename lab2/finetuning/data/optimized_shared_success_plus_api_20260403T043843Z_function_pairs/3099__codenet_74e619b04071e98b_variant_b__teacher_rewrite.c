/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3099
 * Dataset record id: teacher::codenet_74e619b04071e98b_variant_b::grounded_direct_v1
 * sample_id: codenet_74e619b04071e98b_variant_b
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
int apply_triangle_neighborhood_average(const float *input, float *output, int rows, int cols, int stride, const float tri_x[3], const float tri_y[3]) {
    if (!input || !output || !tri_x || !tri_y || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (int block_r = 0; block_r < rows; block_r += 8) {
        int r_end = block_r + 8;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int block_c = 0; block_c < cols; block_c += 8) {
            int c_end = block_c + 8;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = block_r; r < r_end; ++r) {
                const float *in_row = input + r * stride;
                float *out_row = output + r * stride;

                for (int c = block_c; c < c_end; ++c) {
                    float px = (float)c + 0.5f;
                    float py = (float)r + 0.5f;
                    int has_pos = 0;
                    int has_neg = 0;

                    for (int e = 0; e < 3; ++e) {
                        int next = e + 1;
                        if (next == 3) {
                            next = 0;
                        }

                        float ex = tri_x[next] - tri_x[e];
                        float ey = tri_y[next] - tri_y[e];
                        float vx = px - tri_x[e];
                        float vy = py - tri_y[e];
                        float cross = ex * vy - ey * vx;

                        if (cross > 0.0f) {
                            has_pos = 1;
                        } else if (cross < 0.0f) {
                            has_neg = 1;
                        }
                    }

                    if (!(has_pos && has_neg)) {
                        int r0 = (r > 0) ? (r - 1) : r;
                        int r1 = (r + 1 < rows) ? (r + 1) : r;
                        int c0 = (c > 0) ? (c - 1) : c;
                        int c1 = (c + 1 < cols) ? (c + 1) : c;
                        float sum = 0.0f;
                        int count = 0;

                        for (int rr = r0; rr <= r1; ++rr) {
                            const float *nbr_row = input + rr * stride;
                            for (int cc = c0; cc <= c1; ++cc) {
                                sum += nbr_row[cc];
                                ++count;
                            }
                        }

                        out_row[c] = sum / (float)count;
                    } else {
                        out_row[c] = in_row[c];
                    }
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_triangle_neighborhood_average(const float *input, float *output, int rows, int cols, int stride, const float tri_x[3], const float tri_y[3]) {
    if (!input || !output || !tri_x || !tri_y || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    const float tx0 = tri_x[0];
    const float ty0 = tri_y[0];
    const float tx1 = tri_x[1];
    const float ty1 = tri_y[1];
    const float tx2 = tri_x[2];
    const float ty2 = tri_y[2];

    const float ex0 = tx1 - tx0;
    const float ey0 = ty1 - ty0;
    const float ex1 = tx2 - tx1;
    const float ey1 = ty2 - ty1;
    const float ex2 = tx0 - tx2;
    const float ey2 = ty0 - ty2;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    float idx_buf[vlmax];
    for (size_t i = 0; i < vlmax; ++i) {
        idx_buf[i] = (float)i;
    }

    for (int r = 0; r < rows; ++r) {
        const int r0 = (r > 0) ? (r - 1) : r;
        const int r1 = (r + 1 < rows) ? (r + 1) : r;
        const int row_count = r1 - r0 + 1;

        const float *in_row = input + r * stride;
        float *out_row = output + r * stride;

        const float py = (float)r + 0.5f;
        const float t0 = ex0 * (py - ty0);
        const float t1 = ex1 * (py - ty1);
        const float t2 = ex2 * (py - ty2);

        if (cols == 1) {
            float sum = 0.0f;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                sum += input[rr * stride];
                ++count;
            }
            const float avg = sum / (float)count;

            const float px = 0.5f;
            int has_pos = 0;
            int has_neg = 0;
            float cross = t0 - ey0 * (px - tx0);
            if (cross > 0.0f) has_pos = 1;
            else if (cross < 0.0f) has_neg = 1;
            cross = t1 - ey1 * (px - tx1);
            if (cross > 0.0f) has_pos = 1;
            else if (cross < 0.0f) has_neg = 1;
            cross = t2 - ey2 * (px - tx2);
            if (cross > 0.0f) has_pos = 1;
            else if (cross < 0.0f) has_neg = 1;

            out_row[0] = (!(has_pos && has_neg)) ? avg : in_row[0];
            continue;
        }

        {
            float sum = 0.0f;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const float *nbr_row = input + rr * stride;
                sum += nbr_row[0] + nbr_row[1];
                count += 2;
            }
            const float avg = sum / (float)count;

            const float px = 0.5f;
            int has_pos = 0;
            int has_neg = 0;
            float cross = t0 - ey0 * (px - tx0);
            if (cross > 0.0f) has_pos = 1;
            else if (cross < 0.0f) has_neg = 1;
            cross = t1 - ey1 * (px - tx1);
            if (cross > 0.0f) has_pos = 1;
            else if (cross < 0.0f) has_neg = 1;
            cross = t2 - ey2 * (px - tx2);
            if (cross > 0.0f) has_pos = 1;
            else if (cross < 0.0f) has_neg = 1;

            out_row[0] = (!(has_pos && has_neg)) ? avg : in_row[0];
        }

        if (cols > 2) {
            int c = 1;
            const int mid_end = cols - 1;
            const float inv_count = 1.0f / (float)(row_count * 3);
            while (c < mid_end) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_end - c));

                const float *rowp0 = input + r0 * stride;
                vfloat32m1_t sumv = __riscv_vle32_v_f32m1(rowp0 + c - 1, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rowp0 + c, vl), vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rowp0 + c + 1, vl), vl);

                for (int rr = r0 + 1; rr <= r1; ++rr) {
                    const float *rowp = input + rr * stride;
                    sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rowp + c - 1, vl), vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rowp + c, vl), vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, __riscv_vle32_v_f32m1(rowp + c + 1, vl), vl);
                }

                const vfloat32m1_t avgv = __riscv_vfmul_vf_f32m1(sumv, inv_count, vl);

                const vfloat32m1_t idx = __riscv_vle32_v_f32m1(idx_buf, vl);
                const vfloat32m1_t pxv = __riscv_vfadd_vf_f32m1(idx, (float)c + 0.5f, vl);

                const vfloat32m1_t cross0 = __riscv_vfsub_vv_f32m1(
                    __riscv_vfmv_v_f_f32m1(t0, vl),
                    __riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(pxv, tx0, vl), ey0, vl),
                    vl);
                const vfloat32m1_t cross1 = __riscv_vfsub_vv_f32m1(
                    __riscv_vfmv_v_f_f32m1(t1, vl),
                    __riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(pxv, tx1, vl), ey1, vl),
                    vl);
                const vfloat32m1_t cross2 = __riscv_vfsub_vv_f32m1(
                    __riscv_vfmv_v_f_f32m1(t2, vl),
                    __riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(pxv, tx2, vl), ey2, vl),
                    vl);

                const vbool32_t any_pos = __riscv_vmor_mm_b32(
                    __riscv_vmor_mm_b32(__riscv_vmfgt_vf_f32m1_b32(cross0, 0.0f, vl), __riscv_vmfgt_vf_f32m1_b32(cross1, 0.0f, vl), vl),
                    __riscv_vmfgt_vf_f32m1_b32(cross2, 0.0f, vl),
                    vl);
                const vbool32_t any_neg = __riscv_vmor_mm_b32(
                    __riscv_vmor_mm_b32(__riscv_vmflt_vf_f32m1_b32(cross0, 0.0f, vl), __riscv_vmflt_vf_f32m1_b32(cross1, 0.0f, vl), vl),
                    __riscv_vmflt_vf_f32m1_b32(cross2, 0.0f, vl),
                    vl);
                const vbool32_t outside = __riscv_vmand_mm_b32(any_pos, any_neg, vl);

                const vfloat32m1_t inv = __riscv_vle32_v_f32m1(in_row + c, vl);
                const vfloat32m1_t outv = __riscv_vmerge_vvm_f32m1(avgv, inv, outside, vl);
                __riscv_vse32_v_f32m1(out_row + c, outv, vl);

                c += (int)vl;
            }
        }

        {
            float sum = 0.0f;
            int count = 0;
            const int c0 = cols - 2;
            const int c1 = cols - 1;
            for (int rr = r0; rr <= r1; ++rr) {
                const float *nbr_row = input + rr * stride;
                sum += nbr_row[c0] + nbr_row[c1];
                count += 2;
            }
            const float avg = sum / (float)count;

            const float px = (float)(cols - 1) + 0.5f;
            int has_pos = 0;
            int has_neg = 0;
            float cross = t0 - ey0 * (px - tx0);
            if (cross > 0.0f) has_pos = 1;
            else if (cross < 0.0f) has_neg = 1;
            cross = t1 - ey1 * (px - tx1);
            if (cross > 0.0f) has_pos = 1;
            else if (cross < 0.0f) has_neg = 1;
            cross = t2 - ey2 * (px - tx2);
            if (cross > 0.0f) has_pos = 1;
            else if (cross < 0.0f) has_neg = 1;

            out_row[cols - 1] = (!(has_pos && has_neg)) ? avg : in_row[cols - 1];
        }
    }

    return 0;
}
