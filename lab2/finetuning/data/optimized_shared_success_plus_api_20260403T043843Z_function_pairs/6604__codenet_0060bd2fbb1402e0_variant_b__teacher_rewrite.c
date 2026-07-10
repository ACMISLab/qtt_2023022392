/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6604
 * Dataset record id: teacher::codenet_0060bd2fbb1402e0_variant_b::grounded_direct_v1
 * sample_id: codenet_0060bd2fbb1402e0_variant_b
 * split: val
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
void tiled_neighborhood_histogram(const int *src, int rows, int cols, int stride,
                                  int tile_h, int tile_w,
                                  int *dst, int dst_stride,
                                  int *hist, int hist_len) {
    if (!src || !dst || !hist || rows <= 0 || cols <= 0 || stride <= 0 || dst_stride <= 0 ||
        tile_h <= 0 || tile_w <= 0 || hist_len <= 0) {
        return;
    }

    for (int ti = 0; ti < rows; ti += tile_h) {
        int i_end = ti + tile_h;
        if (i_end > rows) {
            i_end = rows;
        }
        int tile_i = ti / tile_h;

        for (int tj = 0; tj < cols; tj += tile_w) {
            int j_end = tj + tile_w;
            if (j_end > cols) {
                j_end = cols;
            }
            int tile_j = tj / tile_w;

            for (int i = ti; i < i_end; ++i) {
                for (int j = tj; j < j_end; ++j) {
                    int out_idx = i * dst_stride + j;
                    if (i == 0 || j == 0 || i == rows - 1 || j == cols - 1) {
                        dst[out_idx] = src[i * stride + j];
                        continue;
                    }

                    int local_sum = 0;
                    for (int di = -1; di <= 1; ++di) {
                        int base = (i + di) * stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            local_sum += src[base + (j + dj)];
                        }
                    }

                    dst[out_idx] = local_sum;
                    int total = tile_i + tile_j + (local_sum & 31);
                    hist[total % hist_len] += 1;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighborhood_histogram(const int *src, int rows, int cols, int stride, int tile_h, int tile_w, int *dst, int dst_stride, int *hist, int hist_len)
{
    if (!src || !dst || !hist || rows <= 0 || cols <= 0 || stride <= 0 || dst_stride <= 0 ||
        tile_h <= 0 || tile_w <= 0 || hist_len <= 0) {
        return;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int ti = 0; ti < rows; ti += tile_h) {
        int i_end = ti + tile_h;
        if (i_end > rows) {
            i_end = rows;
        }
        int tile_i = ti / tile_h;

        for (int tj = 0; tj < cols; tj += tile_w) {
            int j_end = tj + tile_w;
            if (j_end > cols) {
                j_end = cols;
            }
            int tile_j = tj / tile_w;
            const int tile_base = tile_i + tile_j;

            vuint32m1_t vcnt0 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt1 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt2 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt3 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt4 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt5 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt6 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt7 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt8 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt9 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt10 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt11 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt12 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt13 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt14 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt15 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt16 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt17 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt18 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt19 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt20 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt21 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt22 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt23 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt24 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt25 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt26 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt27 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt28 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt29 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt30 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t vcnt31 = __riscv_vmv_v_x_u32m1(0, vlmax);

            for (int i = ti; i < i_end; ++i) {
                int out_row = i * dst_stride;
                int src_row = i * stride;

                if (i == 0 || i == rows - 1) {
                    for (int j = tj; j < j_end; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                        vint32m1_t v = __riscv_vle32_v_i32m1(src + src_row + j, vl);
                        __riscv_vse32_v_i32m1(dst + out_row + j, v, vl);
                        j += (int)vl;
                    }
                    continue;
                }

                int interior_start = tj < 1 ? 1 : tj;
                int interior_end = j_end > (cols - 1) ? (cols - 1) : j_end;

                for (int j = tj; j < interior_start; ++j) {
                    dst[out_row + j] = src[src_row + j];
                }

                for (int j = interior_start; j < interior_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - j));

                    const int *row_m1 = src + (i - 1) * stride + j;
                    const int *row_0 = src + i * stride + j;
                    const int *row_p1 = src + (i + 1) * stride + j;

                    vint32m1_t s00 = __riscv_vle32_v_i32m1(row_m1 - 1, vl);
                    vint32m1_t s01 = __riscv_vle32_v_i32m1(row_m1, vl);
                    vint32m1_t s02 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);
                    vint32m1_t s10 = __riscv_vle32_v_i32m1(row_0 - 1, vl);
                    vint32m1_t s11 = __riscv_vle32_v_i32m1(row_0, vl);
                    vint32m1_t s12 = __riscv_vle32_v_i32m1(row_0 + 1, vl);
                    vint32m1_t s20 = __riscv_vle32_v_i32m1(row_p1 - 1, vl);
                    vint32m1_t s21 = __riscv_vle32_v_i32m1(row_p1, vl);
                    vint32m1_t s22 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(s00, s01, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, s02, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, s10, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, s11, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, s12, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, s20, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, s21, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, s22, vl);

                    __riscv_vse32_v_i32m1(dst + out_row + j, sum, vl);

                    vint32m1_t low5 = __riscv_vand_vx_i32m1(sum, 31, vl);
                    vcnt0 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 0, vl), vcnt0, 1u, vl);
                    vcnt1 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 1, vl), vcnt1, 1u, vl);
                    vcnt2 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 2, vl), vcnt2, 1u, vl);
                    vcnt3 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 3, vl), vcnt3, 1u, vl);
                    vcnt4 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 4, vl), vcnt4, 1u, vl);
                    vcnt5 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 5, vl), vcnt5, 1u, vl);
                    vcnt6 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 6, vl), vcnt6, 1u, vl);
                    vcnt7 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 7, vl), vcnt7, 1u, vl);
                    vcnt8 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 8, vl), vcnt8, 1u, vl);
                    vcnt9 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 9, vl), vcnt9, 1u, vl);
                    vcnt10 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 10, vl), vcnt10, 1u, vl);
                    vcnt11 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 11, vl), vcnt11, 1u, vl);
                    vcnt12 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 12, vl), vcnt12, 1u, vl);
                    vcnt13 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 13, vl), vcnt13, 1u, vl);
                    vcnt14 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 14, vl), vcnt14, 1u, vl);
                    vcnt15 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 15, vl), vcnt15, 1u, vl);
                    vcnt16 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 16, vl), vcnt16, 1u, vl);
                    vcnt17 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 17, vl), vcnt17, 1u, vl);
                    vcnt18 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 18, vl), vcnt18, 1u, vl);
                    vcnt19 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 19, vl), vcnt19, 1u, vl);
                    vcnt20 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 20, vl), vcnt20, 1u, vl);
                    vcnt21 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 21, vl), vcnt21, 1u, vl);
                    vcnt22 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 22, vl), vcnt22, 1u, vl);
                    vcnt23 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 23, vl), vcnt23, 1u, vl);
                    vcnt24 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 24, vl), vcnt24, 1u, vl);
                    vcnt25 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 25, vl), vcnt25, 1u, vl);
                    vcnt26 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 26, vl), vcnt26, 1u, vl);
                    vcnt27 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 27, vl), vcnt27, 1u, vl);
                    vcnt28 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 28, vl), vcnt28, 1u, vl);
                    vcnt29 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 29, vl), vcnt29, 1u, vl);
                    vcnt30 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 30, vl), vcnt30, 1u, vl);
                    vcnt31 = __riscv_vadd_vx_u32m1_m(__riscv_vmseq_vx_i32m1_b32(low5, 31, vl), vcnt31, 1u, vl);

                    j += (int)vl;
                }

                for (int j = interior_end; j < j_end; ++j) {
                    dst[out_row + j] = src[src_row + j];
                }
            }

            vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0, 1);
            vuint32m1_t vsum;
            uint32_t cnt;

            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt0, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 0) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt1, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 1) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt2, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 2) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt3, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 3) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt4, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 4) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt5, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 5) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt6, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 6) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt7, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 7) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt8, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 8) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt9, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 9) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt10, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 10) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt11, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 11) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt12, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 12) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt13, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 13) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt14, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 14) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt15, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 15) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt16, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 16) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt17, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 17) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt18, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 18) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt19, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 19) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt20, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 20) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt21, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 21) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt22, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 22) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt23, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 23) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt24, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 24) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt25, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 25) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt26, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 26) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt27, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 27) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt28, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 28) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt29, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 29) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt30, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 30) % hist_len] += (int)cnt;
            }
            vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt31, vinit, vlmax);
            cnt = __riscv_vmv_x_s_u32m1_u32(vsum);
            if (cnt) {
                hist[(tile_base + 31) % hist_len] += (int)cnt;
            }
        }
    }
}
