/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2076
 * Dataset record id: teacher::codenet_4abe4f11211d382c_variant_b::grounded_direct_v1
 * sample_id: codenet_4abe4f11211d382c_variant_b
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
int neighborhood_rank_accumulate(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride, int block_h, int block_w) {
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        dst[r * dst_stride] = 0;
        if (cols > 1) {
            dst[r * dst_stride + (cols - 1)] = 0;
        }
    }
    for (int c = 0; c < cols; ++c) {
        dst[c] = 0;
        if (rows > 1) {
            dst[(rows - 1) * dst_stride + c] = 0;
        }
    }

    int total = 0;
    for (int br = 1; br < rows - 1; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows - 1) r_end = rows - 1;

        for (int bc = 1; bc < cols - 1; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int center = src[r * src_stride + c];
                    int score = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        int row_off = rr * src_stride;
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (rr == r && cc == c) continue;
                            int neighbor = src[row_off + cc];
                            if (neighbor > center) {
                                score += neighbor - center;
                            }
                        }
                    }

                    dst[r * dst_stride + c] = score;
                    total += score;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_rank_accumulate(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        dst[r * dst_stride] = 0;
        if (cols > 1) {
            dst[r * dst_stride + (cols - 1)] = 0;
        }
    }
    for (int c = 0; c < cols; ++c) {
        dst[c] = 0;
        if (rows > 1) {
            dst[(rows - 1) * dst_stride + c] = 0;
        }
    }

    const size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t v_total = vzero;

    for (int br = 1; br < rows - 1; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows - 1) r_end = rows - 1;

        for (int bc = 1; bc < cols - 1; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = br; r < r_end; ++r) {
                const int *rowm1 = src + (r - 1) * src_stride;
                const int *row0 = src + r * src_stride;
                const int *rowp1 = src + (r + 1) * src_stride;
                int *dst_row = dst + r * dst_stride;

                for (int c = bc; c < c_end; c += (int)vl) {
                    const size_t remain = (size_t)(c_end - c);
                    const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)remain, vl);

                    const int32_t *center_ptr = (const int32_t *)(row0 + c);
                    const vint32m1_t v_center = __riscv_vle32_v_i32m1_m(m, center_ptr, vl);

                    vint32m1_t v_score = vzero;

                    vint32m1_t v_n = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(rowm1 + c - 1), vl);
                    vint32m1_t v_d = __riscv_vsub_vv_i32m1(v_n, v_center, vl);
                    v_score = __riscv_vadd_vv_i32m1(v_score, __riscv_vmax_vx_i32m1(v_d, 0, vl), vl);

                    v_n = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(rowm1 + c), vl);
                    v_d = __riscv_vsub_vv_i32m1(v_n, v_center, vl);
                    v_score = __riscv_vadd_vv_i32m1(v_score, __riscv_vmax_vx_i32m1(v_d, 0, vl), vl);

                    v_n = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(rowm1 + c + 1), vl);
                    v_d = __riscv_vsub_vv_i32m1(v_n, v_center, vl);
                    v_score = __riscv_vadd_vv_i32m1(v_score, __riscv_vmax_vx_i32m1(v_d, 0, vl), vl);

                    v_n = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row0 + c - 1), vl);
                    v_d = __riscv_vsub_vv_i32m1(v_n, v_center, vl);
                    v_score = __riscv_vadd_vv_i32m1(v_score, __riscv_vmax_vx_i32m1(v_d, 0, vl), vl);

                    v_n = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row0 + c + 1), vl);
                    v_d = __riscv_vsub_vv_i32m1(v_n, v_center, vl);
                    v_score = __riscv_vadd_vv_i32m1(v_score, __riscv_vmax_vx_i32m1(v_d, 0, vl), vl);

                    v_n = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(rowp1 + c - 1), vl);
                    v_d = __riscv_vsub_vv_i32m1(v_n, v_center, vl);
                    v_score = __riscv_vadd_vv_i32m1(v_score, __riscv_vmax_vx_i32m1(v_d, 0, vl), vl);

                    v_n = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(rowp1 + c), vl);
                    v_d = __riscv_vsub_vv_i32m1(v_n, v_center, vl);
                    v_score = __riscv_vadd_vv_i32m1(v_score, __riscv_vmax_vx_i32m1(v_d, 0, vl), vl);

                    v_n = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(rowp1 + c + 1), vl);
                    v_d = __riscv_vsub_vv_i32m1(v_n, v_center, vl);
                    v_score = __riscv_vadd_vv_i32m1(v_score, __riscv_vmax_vx_i32m1(v_d, 0, vl), vl);

                    __riscv_vse32_v_i32m1_m(m, (int32_t *)(dst_row + c), v_score, vl);
                    v_total = __riscv_vadd_vv_i32m1_m(m, v_total, v_score, vl);
                }
            }
        }
    }

    const vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(v_total, vzero, vl);
    int32_t total;
    __riscv_vse32_v_i32m1(&total, v_sum, (size_t)1);
    return (int)total;
}
