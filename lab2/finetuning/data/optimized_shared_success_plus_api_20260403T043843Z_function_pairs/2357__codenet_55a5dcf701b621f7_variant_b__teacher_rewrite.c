/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2357
 * Dataset record id: teacher::codenet_55a5dcf701b621f7_variant_b::grounded_direct_v1
 * sample_id: codenet_55a5dcf701b621f7_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void fuse_block_neighborhood_affine(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w, int a, int b, int mod)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0 || mod <= 0) {
        return;
    }

    for (int bi = 0; bi < rows; bi += block_h) {
        int i_end = bi + block_h;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_w) {
            int j_end = bj + block_w;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                const int *src_row = src + i * stride;
                int *dst_row = dst + i * stride;

                for (int j = bj; j < j_end; ++j) {
                    int neighbor_sum = 0;
                    int neighbor_count = 0;

                    for (int ni = i - 1; ni <= i + 1; ++ni) {
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }

                        const int *nrow = src + ni * stride;
                        for (int nj = j - 1; nj <= j + 1; ++nj) {
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            neighbor_sum += nrow[nj];
                            ++neighbor_count;
                        }
                    }

                    int local_bias = (i - bi) * 3 + (j - bj);
                    int mixed = src_row[j] + neighbor_sum - neighbor_sum / neighbor_count + local_bias;
                    int v = mixed * a + b;
                    v %= mod;
                    if (v < 0) {
                        v += mod;
                    }

                    dst_row[j] = v;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fuse_block_neighborhood_affine(const int *src, int *dst, int rows, int cols, int stride, int block_h, int block_w, int a, int b, int mod)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0 || mod <= 0) {
        return;
    }

    for (int bi = 0; bi < rows; bi += block_h) {
        int i_end = bi + block_h;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_w) {
            int j_end = bj + block_w;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                const int *src_row = src + i * stride;
                int *dst_row = dst + i * stride;

                int interior_start = bj < 1 ? 1 : bj;
                int interior_end = j_end > (cols - 1) ? (cols - 1) : j_end;

                if (i <= 0 || i >= rows - 1 || interior_start >= interior_end) {
                    for (int j = bj; j < j_end; ++j) {
                        int neighbor_sum = 0;
                        int neighbor_count = 0;

                        for (int ni = i - 1; ni <= i + 1; ++ni) {
                            if (ni < 0 || ni >= rows) {
                                continue;
                            }
                            const int *nrow = src + ni * stride;
                            for (int nj = j - 1; nj <= j + 1; ++nj) {
                                if (nj < 0 || nj >= cols) {
                                    continue;
                                }
                                neighbor_sum += nrow[nj];
                                ++neighbor_count;
                            }
                        }

                        int local_bias = (i - bi) * 3 + (j - bj);
                        int mixed = src_row[j] + neighbor_sum - neighbor_sum / neighbor_count + local_bias;
                        int v = mixed * a + b;
                        v %= mod;
                        if (v < 0) {
                            v += mod;
                        }
                        dst_row[j] = v;
                    }
                    continue;
                }

                for (int j = bj; j < interior_start; ++j) {
                    int neighbor_sum = 0;
                    int neighbor_count = 0;

                    for (int ni = i - 1; ni <= i + 1; ++ni) {
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        const int *nrow = src + ni * stride;
                        for (int nj = j - 1; nj <= j + 1; ++nj) {
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            neighbor_sum += nrow[nj];
                            ++neighbor_count;
                        }
                    }

                    int local_bias = (i - bi) * 3 + (j - bj);
                    int mixed = src_row[j] + neighbor_sum - neighbor_sum / neighbor_count + local_bias;
                    int v = mixed * a + b;
                    v %= mod;
                    if (v < 0) {
                        v += mod;
                    }
                    dst_row[j] = v;
                }

                const int *row_m1 = src + (i - 1) * stride;
                const int *row_0 = src + i * stride;
                const int *row_p1 = src + (i + 1) * stride;

                for (int j = interior_start; j < interior_end; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - j));

                    vint32m1_t r0_l = __riscv_vle32_v_i32m1(row_m1 + j - 1, vl);
                    vint32m1_t r0_c = __riscv_vle32_v_i32m1(row_m1 + j, vl);
                    vint32m1_t r0_r = __riscv_vle32_v_i32m1(row_m1 + j + 1, vl);

                    vint32m1_t r1_l = __riscv_vle32_v_i32m1(row_0 + j - 1, vl);
                    vint32m1_t r1_c = __riscv_vle32_v_i32m1(row_0 + j, vl);
                    vint32m1_t r1_r = __riscv_vle32_v_i32m1(row_0 + j + 1, vl);

                    vint32m1_t r2_l = __riscv_vle32_v_i32m1(row_p1 + j - 1, vl);
                    vint32m1_t r2_c = __riscv_vle32_v_i32m1(row_p1 + j, vl);
                    vint32m1_t r2_r = __riscv_vle32_v_i32m1(row_p1 + j + 1, vl);

                    vint32m1_t s0 = __riscv_vadd_vv_i32m1(r0_l, r0_c, vl);
                    s0 = __riscv_vadd_vv_i32m1(s0, r0_r, vl);
                    vint32m1_t s1 = __riscv_vadd_vv_i32m1(r1_l, r1_c, vl);
                    s1 = __riscv_vadd_vv_i32m1(s1, r1_r, vl);
                    vint32m1_t s2 = __riscv_vadd_vv_i32m1(r2_l, r2_c, vl);
                    s2 = __riscv_vadd_vv_i32m1(s2, r2_r, vl);

                    vint32m1_t nsum_v = __riscv_vadd_vv_i32m1(s0, s1, vl);
                    nsum_v = __riscv_vadd_vv_i32m1(nsum_v, s2, vl);
                    vint32m1_t src_v = __riscv_vle32_v_i32m1(src_row + j, vl);

                    int bias_base = (i - bi) * 3 - bj + j;
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid);
                    vint32m1_t local_bias_v = __riscv_vadd_vx_i32m1(vid_i, bias_base, vl);

                    vint32m1_t ndiv_v = __riscv_vdiv_vx_i32m1(nsum_v, 9, vl);
                    vint32m1_t mixed_v = __riscv_vadd_vv_i32m1(src_v, nsum_v, vl);
                    mixed_v = __riscv_vsub_vv_i32m1(mixed_v, ndiv_v, vl);
                    mixed_v = __riscv_vadd_vv_i32m1(mixed_v, local_bias_v, vl);

                    vint32m1_t v_v = __riscv_vmul_vx_i32m1(mixed_v, a, vl);
                    v_v = __riscv_vadd_vx_i32m1(v_v, b, vl);
                    v_v = __riscv_vrem_vx_i32m1(v_v, mod, vl);
                    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v_v, 0, vl);
                    v_v = __riscv_vadd_vx_i32m1_mu(mneg, v_v, v_v, mod, vl);

                    __riscv_vse32_v_i32m1(dst_row + j, v_v, vl);

                    j += (int)vl;
                }

                for (int j = interior_end; j < j_end; ++j) {
                    int neighbor_sum = 0;
                    int neighbor_count = 0;

                    for (int ni = i - 1; ni <= i + 1; ++ni) {
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        const int *nrow = src + ni * stride;
                        for (int nj = j - 1; nj <= j + 1; ++nj) {
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            neighbor_sum += nrow[nj];
                            ++neighbor_count;
                        }
                    }

                    int local_bias = (i - bi) * 3 + (j - bj);
                    int mixed = src_row[j] + neighbor_sum - neighbor_sum / neighbor_count + local_bias;
                    int v = mixed * a + b;
                    v %= mod;
                    if (v < 0) {
                        v += mod;
                    }
                    dst_row[j] = v;
                }
            }
        }
    }
}
