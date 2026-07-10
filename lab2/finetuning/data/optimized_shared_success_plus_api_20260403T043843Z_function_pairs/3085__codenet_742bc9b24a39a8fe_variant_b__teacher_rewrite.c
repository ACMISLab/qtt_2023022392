/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3085
 * Dataset record id: teacher::codenet_742bc9b24a39a8fe_variant_b::grounded_direct_v1
 * sample_id: codenet_742bc9b24a39a8fe_variant_b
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
int blocked_stencil_blend(const double *src, double *dst, int rows, int cols, int src_stride, int dst_stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }
    if (block_h <= 0) {
        block_h = 1;
    }
    if (block_w <= 0) {
        block_w = 1;
    }

    const int kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            double tile_sum = 0.0;
            int tile_count = 0;

            for (int r = br; r < r_end; ++r) {
                const double *srow = src + r * src_stride;
                for (int c = bc; c < c_end; ++c) {
                    tile_sum += srow[c];
                    ++tile_count;
                }
            }

            double tile_mean = tile_count > 0 ? tile_sum / (double)tile_count : 0.0;

            for (int r = br; r < r_end; ++r) {
                double *drow = dst + r * dst_stride;
                for (int c = bc; c < c_end; ++c) {
                    double acc = 0.0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0) {
                            rr = 0;
                        } else if (rr >= rows) {
                            rr = rows - 1;
                        }

                        const double *nrow = src + rr * src_stride;

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0) {
                                cc = 0;
                            } else if (cc >= cols) {
                                cc = cols - 1;
                            }

                            acc += nrow[cc] * (double)kernel[dr + 1][dc + 1];
                        }
                    }

                    drow[c] = 0.8 * (acc / 16.0) + 0.2 * tile_mean;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_stencil_blend(const double *src, double *dst, int rows, int cols, int src_stride, int dst_stride, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }
    if (block_h <= 0) {
        block_h = 1;
    }
    if (block_w <= 0) {
        block_w = 1;
    }

    const double blend_scale = 0.05; // 0.8 / 16.0

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            double tile_sum = 0.0;
            int tile_count = 0;
            const int tile_w = c_end - bc;

            for (int r = br; r < r_end; ++r) {
                const double *srow = src + (size_t)r * (size_t)src_stride;
                for (int c = bc; c < c_end; ++c) {
                    tile_sum += srow[c];
                }
                tile_count += tile_w;
            }

            const double tile_mean = (tile_count > 0) ? (tile_sum / (double)tile_count) : 0.0;
            const double tile_bias = 0.2 * tile_mean;

            for (int r = br; r < r_end; ++r) {
                double *drow = dst + (size_t)r * (size_t)dst_stride;

                if (r == 0 || r == rows - 1 || cols < 3) {
                    for (int c = bc; c < c_end; ++c) {
                        double acc = 0.0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0) {
                                rr = 0;
                            } else if (rr >= rows) {
                                rr = rows - 1;
                            }
                            const double *nrow = src + (size_t)rr * (size_t)src_stride;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0) {
                                    cc = 0;
                                } else if (cc >= cols) {
                                    cc = cols - 1;
                                }
                                int w = (dr == 0 ? (dc == 0 ? 4 : 2) : (dc == 0 ? 2 : 1));
                                acc += nrow[cc] * (double)w;
                            }
                        }
                        drow[c] = acc * blend_scale + tile_bias;
                    }
                    continue;
                }

                const double *row_up = src + (size_t)(r - 1) * (size_t)src_stride;
                const double *row_md = src + (size_t)r * (size_t)src_stride;
                const double *row_dn = src + (size_t)(r + 1) * (size_t)src_stride;

                int c = bc;
                if (c < c_end && c == 0) {
                    const int col0 = 0;
                    double acc = 0.0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        const int rr = r + dr;
                        const double *nrow = src + (size_t)rr * (size_t)src_stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = col0 + dc;
                            if (cc < 0) {
                                cc = 0;
                            } else if (cc >= cols) {
                                cc = cols - 1;
                            }
                            int w = (dr == 0 ? (dc == 0 ? 4 : 2) : (dc == 0 ? 2 : 1));
                            acc += nrow[cc] * (double)w;
                        }
                    }
                    drow[col0] = acc * blend_scale + tile_bias;
                    c = 1;
                }

                int c_vec_begin = c;
                if (c_vec_begin < 1) {
                    c_vec_begin = 1;
                }
                if (c_vec_begin < bc) {
                    c_vec_begin = bc;
                }

                int c_vec_end = c_end;
                if (c_vec_end > cols - 1) {
                    c_vec_end = cols - 1;
                }

                for (; c < c_vec_begin; ++c) {
                    double acc = 0.0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        const int rr = r + dr;
                        const double *nrow = src + (size_t)rr * (size_t)src_stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0) {
                                cc = 0;
                            } else if (cc >= cols) {
                                cc = cols - 1;
                            }
                            int w = (dr == 0 ? (dc == 0 ? 4 : 2) : (dc == 0 ? 2 : 1));
                            acc += nrow[cc] * (double)w;
                        }
                    }
                    drow[c] = acc * blend_scale + tile_bias;
                }

                c = c_vec_begin;
                while (c < c_vec_end) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(c_vec_end - c));

                    vfloat64m1_t up_l = __riscv_vle64_v_f64m1(row_up + (c - 1), vl);
                    vfloat64m1_t up_m = __riscv_vle64_v_f64m1(row_up + c, vl);
                    vfloat64m1_t up_r = __riscv_vle64_v_f64m1(row_up + (c + 1), vl);

                    vfloat64m1_t md_l = __riscv_vle64_v_f64m1(row_md + (c - 1), vl);
                    vfloat64m1_t md_m = __riscv_vle64_v_f64m1(row_md + c, vl);
                    vfloat64m1_t md_r = __riscv_vle64_v_f64m1(row_md + (c + 1), vl);

                    vfloat64m1_t dn_l = __riscv_vle64_v_f64m1(row_dn + (c - 1), vl);
                    vfloat64m1_t dn_m = __riscv_vle64_v_f64m1(row_dn + c, vl);
                    vfloat64m1_t dn_r = __riscv_vle64_v_f64m1(row_dn + (c + 1), vl);

                    vfloat64m1_t sum_corners = __riscv_vfadd_vv_f64m1(up_l, up_r, vl);
                    sum_corners = __riscv_vfadd_vv_f64m1(sum_corners, dn_l, vl);
                    sum_corners = __riscv_vfadd_vv_f64m1(sum_corners, dn_r, vl);

                    vfloat64m1_t sum_edges = __riscv_vfadd_vv_f64m1(up_m, dn_m, vl);
                    sum_edges = __riscv_vfadd_vv_f64m1(sum_edges, md_l, vl);
                    sum_edges = __riscv_vfadd_vv_f64m1(sum_edges, md_r, vl);

                    vfloat64m1_t accv = __riscv_vfmacc_vf_f64m1(sum_corners, 2.0, sum_edges, vl);
                    accv = __riscv_vfmacc_vf_f64m1(accv, 4.0, md_m, vl);

                    vfloat64m1_t vbias = __riscv_vfmv_v_f_f64m1(tile_bias, vl);
                    vfloat64m1_t outv = __riscv_vfmacc_vf_f64m1(vbias, blend_scale, accv, vl);
                    __riscv_vse64_v_f64m1(drow + c, outv, vl);
                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    double acc = 0.0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        const int rr = r + dr;
                        const double *nrow = src + (size_t)rr * (size_t)src_stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0) {
                                cc = 0;
                            } else if (cc >= cols) {
                                cc = cols - 1;
                            }
                            int w = (dr == 0 ? (dc == 0 ? 4 : 2) : (dc == 0 ? 2 : 1));
                            acc += nrow[cc] * (double)w;
                        }
                    }
                    drow[c] = acc * blend_scale + tile_bias;
                }
            }
        }
    }

    return 0;
}
