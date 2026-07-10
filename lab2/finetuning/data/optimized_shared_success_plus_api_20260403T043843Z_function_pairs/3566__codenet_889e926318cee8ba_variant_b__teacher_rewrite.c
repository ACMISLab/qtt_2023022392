/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3566
 * Dataset record id: teacher::codenet_889e926318cee8ba_variant_b::grounded_direct_v1
 * sample_id: codenet_889e926318cee8ba_variant_b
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
int detect_two_hotspots(const int *grid, int rows, int cols, int stride, int threshold, int *coords) {
    int best_sum[2] = { -2147483647, -2147483647 };
    int best_r[2] = { -1, -1 };
    int best_c[2] = { -1, -1 };

    if (!grid || !coords || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int candidate_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = grid + (r + dr) * stride + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    candidate_sum += row_ptr[dc];
                }
            }

            int candidate_r = r;
            int candidate_c = c;
            for (int i = 0; i < 2; ++i) {
                if (candidate_sum > best_sum[i]) {
                    int tmp_sum = best_sum[i];
                    int tmp_r = best_r[i];
                    int tmp_c = best_c[i];

                    best_sum[i] = candidate_sum;
                    best_r[i] = candidate_r;
                    best_c[i] = candidate_c;

                    candidate_sum = tmp_sum;
                    candidate_r = tmp_r;
                    candidate_c = tmp_c;
                }
            }
        }
    }

    coords[0] = best_r[0];
    coords[1] = best_c[0];
    coords[2] = best_r[1];
    coords[3] = best_c[1];

    return best_sum[0] >= threshold && best_sum[1] >= threshold;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_two_hotspots(const int *grid, int rows, int cols, int stride, int threshold, int *coords)
{
    int best_sum[2] = { -2147483647, -2147483647 };
    int best_r[2] = { -1, -1 };
    int best_c[2] = { -1, -1 };

    if (!grid || !coords || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    {
        int count = cols - 2;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vbest1 = __riscv_vmv_v_x_i32m1(-2147483647, vlmax);
        vint32m1_t vbest2 = __riscv_vmv_v_x_i32m1(-2147483647, vlmax);
        vuint32m1_t vidx1 = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vlmax);
        vuint32m1_t vidx2 = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vlmax);

        for (int r = 1; r < rows - 1; ++r) {
            const int *row0 = grid + (r - 1) * stride;
            const int *row1 = grid + r * stride;
            const int *row2 = grid + (r + 1) * stride;
            unsigned base_row = (unsigned)(r - 1) * (unsigned)count;

            for (int i = 0; i < count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

                vint32m1_t r0_l = __riscv_vle32_v_i32m1(row0 + i, vl);
                vint32m1_t r0_m = __riscv_vle32_v_i32m1(row0 + i + 1, vl);
                vint32m1_t r0_r = __riscv_vle32_v_i32m1(row0 + i + 2, vl);

                vint32m1_t r1_l = __riscv_vle32_v_i32m1(row1 + i, vl);
                vint32m1_t r1_m = __riscv_vle32_v_i32m1(row1 + i + 1, vl);
                vint32m1_t r1_r = __riscv_vle32_v_i32m1(row1 + i + 2, vl);

                vint32m1_t r2_l = __riscv_vle32_v_i32m1(row2 + i, vl);
                vint32m1_t r2_m = __riscv_vle32_v_i32m1(row2 + i + 1, vl);
                vint32m1_t r2_r = __riscv_vle32_v_i32m1(row2 + i + 2, vl);

                vint32m1_t sum0 = __riscv_vadd_vv_i32m1(r0_l, r0_m, vl);
                sum0 = __riscv_vadd_vv_i32m1(sum0, r0_r, vl);

                vint32m1_t sum1 = __riscv_vadd_vv_i32m1(r1_l, r1_m, vl);
                sum1 = __riscv_vadd_vv_i32m1(sum1, r1_r, vl);

                vint32m1_t sum2 = __riscv_vadd_vv_i32m1(r2_l, r2_m, vl);
                sum2 = __riscv_vadd_vv_i32m1(sum2, r2_r, vl);

                vint32m1_t total = __riscv_vadd_vv_i32m1(sum0, sum1, vl);
                total = __riscv_vadd_vv_i32m1(total, sum2, vl);

                vuint32m1_t vindex =
                    __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), base_row + (unsigned)i, vl);

                vbool32_t m1 = __riscv_vmslt_vv_i32m1_b32(vbest1, total, vl);
                vbest2 = __riscv_vmerge_vvm_i32m1(vbest2, vbest1, m1, vl);
                vidx2 = __riscv_vmerge_vvm_u32m1(vidx2, vidx1, m1, vl);
                vbest1 = __riscv_vmerge_vvm_i32m1(vbest1, total, m1, vl);
                vidx1 = __riscv_vmerge_vvm_u32m1(vidx1, vindex, m1, vl);

                vbool32_t m2 = __riscv_vmslt_vv_i32m1_b32(vbest2, total, vl);
                m2 = __riscv_vmand_mm_b32(m2, __riscv_vmnot_m_b32(m1, vl), vl);
                vbest2 = __riscv_vmerge_vvm_i32m1(vbest2, total, m2, vl);
                vidx2 = __riscv_vmerge_vvm_u32m1(vidx2, vindex, m2, vl);

                i += (int)vl;
            }
        }

        int32_t best1_buf[vlmax];
        int32_t best2_buf[vlmax];
        uint32_t idx1_buf[vlmax];
        uint32_t idx2_buf[vlmax];
        __riscv_vse32_v_i32m1(best1_buf, vbest1, vlmax);
        __riscv_vse32_v_i32m1(best2_buf, vbest2, vlmax);
        __riscv_vse32_v_u32m1(idx1_buf, vidx1, vlmax);
        __riscv_vse32_v_u32m1(idx2_buf, vidx2, vlmax);

        int g1_sum = -2147483647;
        int g2_sum = -2147483647;
        uint32_t g1_idx = 0xFFFFFFFFu;
        uint32_t g2_idx = 0xFFFFFFFFu;

        for (size_t lane = 0; lane < vlmax; ++lane) {
            int s = best1_buf[lane];
            uint32_t idx = idx1_buf[lane];
            if (idx != 0xFFFFFFFFu) {
                if (s > g1_sum || (s == g1_sum && idx < g1_idx)) {
                    g2_sum = g1_sum;
                    g2_idx = g1_idx;
                    g1_sum = s;
                    g1_idx = idx;
                } else if (idx != g1_idx && (s > g2_sum || (s == g2_sum && idx < g2_idx))) {
                    g2_sum = s;
                    g2_idx = idx;
                }
            }

            s = best2_buf[lane];
            idx = idx2_buf[lane];
            if (idx != 0xFFFFFFFFu) {
                if (s > g1_sum || (s == g1_sum && idx < g1_idx)) {
                    g2_sum = g1_sum;
                    g2_idx = g1_idx;
                    g1_sum = s;
                    g1_idx = idx;
                } else if (idx != g1_idx && (s > g2_sum || (s == g2_sum && idx < g2_idx))) {
                    g2_sum = s;
                    g2_idx = idx;
                }
            }
        }

        best_sum[0] = g1_sum;
        if (g1_idx != 0xFFFFFFFFu) {
            best_r[0] = (int)(g1_idx / (uint32_t)count) + 1;
            best_c[0] = (int)(g1_idx % (uint32_t)count) + 1;
        }

        best_sum[1] = g2_sum;
        if (g2_idx != 0xFFFFFFFFu) {
            best_r[1] = (int)(g2_idx / (uint32_t)count) + 1;
            best_c[1] = (int)(g2_idx % (uint32_t)count) + 1;
        }
    }

    coords[0] = best_r[0];
    coords[1] = best_c[0];
    coords[2] = best_r[1];
    coords[3] = best_c[1];

    return best_sum[0] >= threshold && best_sum[1] >= threshold;
}
