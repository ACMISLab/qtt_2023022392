/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2765
 * Dataset record id: teacher::codenet_661e3064092b4839_variant_b::grounded_direct_v1
 * sample_id: codenet_661e3064092b4839_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void compute_block_weighted_centroids(
    const float *grid,
    int rows,
    int cols,
    int stride,
    int block_h,
    int block_w,
    float *centroid_y,
    float *centroid_x,
    int out_stride)
{
    int br, bc, r, c;

    if (!grid || !centroid_y || !centroid_x) return;
    if (rows <= 0 || cols <= 0 || stride < cols) return;
    if (block_h <= 0 || block_w <= 0 || out_stride <= 0) return;

    for (br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            double sum_w = 0.0;
            double sum_y = 0.0;
            double sum_x = 0.0;
            int out_r = br / block_h;
            int out_c = bc / block_w;
            int out_idx;

            if (c_end > cols) c_end = cols;

            for (r = br; r < r_end; ++r) {
                int base = r * stride;
                for (c = bc; c < c_end; ++c) {
                    float w = grid[base + c];
                    if (w > 0.0f) {
                        sum_w += (double)w;
                        sum_y += (double)w * (double)(r - br);
                        sum_x += (double)w * (double)(c - bc);
                    }
                }
            }

            out_idx = out_r * out_stride + out_c;
            if (sum_w > 0.0) {
                centroid_y[out_idx] = (float)(sum_y / sum_w);
                centroid_x[out_idx] = (float)(sum_x / sum_w);
            } else {
                centroid_y[out_idx] = -1.0f;
                centroid_x[out_idx] = -1.0f;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_block_weighted_centroids(const float *grid, int rows, int cols, int stride, int block_h,
                                      int block_w, float *centroid_y, float *centroid_x,
                                      int out_stride) {
    if (!grid || !centroid_y || !centroid_x) return;
    if (rows <= 0 || cols <= 0 || stride < cols) return;
    if (block_h <= 0 || block_w <= 0 || out_stride <= 0) return;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;
        int out_r = br / block_h;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;
            int out_c = bc / block_w;
            int out_idx = out_r * out_stride + out_c;

            double sum_w = 0.0;
            double sum_y = 0.0;
            double sum_x = 0.0;

            size_t ncols = (size_t)(c_end - bc);
            if (ncols != 0) {
                size_t vlmax = __riscv_vsetvl_e64m2(ncols);
                vfloat64m2_t vsum_w = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
                vfloat64m2_t vsum_y = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
                vfloat64m2_t vsum_x = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

                for (int r = br; r < r_end; ++r) {
                    const float *row_ptr = grid + (ptrdiff_t)((long long)r * (long long)stride);
                    double y_off = (double)(r - br);

                    int c = bc;
                    while (c < c_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                        vfloat32m1_t vw = __riscv_vle32_v_f32m1(row_ptr + c, vl);
                        vw = __riscv_vfmax_vf_f32m1(vw, 0.0f, vl);

                        vfloat64m2_t vw64 = __riscv_vfwcvt_f_f_v_f64m2(vw, vl);
                        vsum_w = __riscv_vfadd_vv_f64m2(vsum_w, vw64, vl);

                        vfloat64m2_t vwy = __riscv_vfmul_vf_f64m2(vw64, y_off, vl);
                        vsum_y = __riscv_vfadd_vv_f64m2(vsum_y, vwy, vl);

                        vuint64m2_t vid = __riscv_vid_v_u64m2(vl);
                        unsigned long long x_base = (unsigned long long)(c - bc);
                        vuint64m2_t vx = __riscv_vadd_vx_u64m2(vid, x_base, vl);
                        vfloat64m2_t vx64 = __riscv_vfcvt_f_xu_v_f64m2(vx, vl);

                        vfloat64m2_t vwx = __riscv_vfmul_vv_f64m2(vw64, vx64, vl);
                        vsum_x = __riscv_vfadd_vv_f64m2(vsum_x, vwx, vl);

                        c += (int)vl;
                    }
                }

                vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
                vfloat64m1_t red_w = __riscv_vfredusum_vs_f64m2_f64m1(vsum_w, v0, vlmax);
                vfloat64m1_t red_y = __riscv_vfredusum_vs_f64m2_f64m1(vsum_y, v0, vlmax);
                vfloat64m1_t red_x = __riscv_vfredusum_vs_f64m2_f64m1(vsum_x, v0, vlmax);

                sum_w = __riscv_vfmv_f_s_f64m1_f64(red_w);
                sum_y = __riscv_vfmv_f_s_f64m1_f64(red_y);
                sum_x = __riscv_vfmv_f_s_f64m1_f64(red_x);
            }

            if (sum_w > 0.0) {
                centroid_y[out_idx] = (float)(sum_y / sum_w);
                centroid_x[out_idx] = (float)(sum_x / sum_w);
            } else {
                centroid_y[out_idx] = -1.0f;
                centroid_x[out_idx] = -1.0f;
            }
        }
    }
}
