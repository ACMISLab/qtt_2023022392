/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5018
 * Dataset record id: teacher::codenet_c490981304b3a7c4_variant_b::grounded_direct_v1
 * sample_id: codenet_c490981304b3a7c4_variant_b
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
int pascal_block_neighbor_smooth(const int *src, int *dst, int rows, int cols, int order)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || order < 0 || order > 12) {
        return -1;
    }

    int coeff[13] = {0};
    coeff[0] = 1;
    for (int r = 1; r <= order; ++r) {
        coeff[r] = 1;
        for (int c = r - 1; c > 0; --c) {
            coeff[c] = coeff[c] + coeff[c - 1];
        }
    }

    const int block = 8;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int y = br; y < r_end; ++y) {
                for (int x = bc; x < c_end; ++x) {
                    long long acc = 0;
                    long long wsum = 0;

                    for (int ky = 0; ky <= order; ++ky) {
                        int yy = y - ky;
                        if (yy < 0) {
                            break;
                        }

                        const int *row_ptr = src + yy * cols;
                        int wy = coeff[ky];

                        for (int kx = 0; kx <= order; ++kx) {
                            int xx = x - kx;
                            if (xx < 0) {
                                break;
                            }

                            long long w = (long long)wy * (long long)coeff[kx];
                            acc += (long long)row_ptr[xx] * w;
                            wsum += w;
                        }
                    }

                    dst[y * cols + x] = (int)(acc / wsum);
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pascal_block_neighbor_smooth(const int *src, int *dst, int rows, int cols, int order)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || order < 0 || order > 12) {
        return -1;
    }

    int coeff[13] = {0};
    coeff[0] = 1;
    for (int r = 1; r <= order; ++r) {
        coeff[r] = 1;
        for (int c = r - 1; c > 0; --c) {
            coeff[c] = coeff[c] + coeff[c - 1];
        }
    }

    int kx_sum = 0;
    for (int kx = 0; kx <= order; ++kx) {
        kx_sum += coeff[kx];
    }

    const int block = 8;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int y = br; y < r_end; ++y) {
                int ky_max = (y < order) ? y : order;
                int ky_sum = 0;
                for (int ky = 0; ky <= ky_max; ++ky) {
                    ky_sum += coeff[ky];
                }
                int wsum_full = ky_sum * kx_sum;

                int scalar_end = c_end;
                if (scalar_end > order) {
                    scalar_end = order;
                }
                if (scalar_end < bc) {
                    scalar_end = bc;
                }

                for (int x = bc; x < scalar_end; ++x) {
                    long long acc = 0;
                    long long wsum = 0;

                    for (int ky = 0; ky <= ky_max; ++ky) {
                        int yy = y - ky;
                        const int *row_ptr = src + yy * cols;
                        int wy = coeff[ky];

                        int kx_lim = (x < order) ? x : order;
                        for (int kx = 0; kx <= kx_lim; ++kx) {
                            int xx = x - kx;
                            long long w = (long long)wy * (long long)coeff[kx];
                            acc += (long long)row_ptr[xx] * w;
                            wsum += w;
                        }
                    }

                    dst[y * cols + x] = (int)(acc / wsum);
                }

                int x = bc;
                if (x < order) {
                    x = order;
                }

                while (x < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - x));
                    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

                    for (int ky = 0; ky <= ky_max; ++ky) {
                        int yy = y - ky;
                        const int *row_ptr = src + yy * cols;
                        int wy = coeff[ky];

                        for (int kx = 0; kx <= order; ++kx) {
                            int w = wy * coeff[kx];
                            const int32_t *p = (const int32_t *)(row_ptr + (x - kx));
                            vint32m1_t vsrc = __riscv_vle32_v_i32m1(p, vl);
                            vacc = __riscv_vwmacc_vx_i64m2(vacc, (int64_t)w, vsrc, vl);
                        }
                    }

                    vint64m2_t vq = __riscv_vdiv_vx_i64m2(vacc, (long long)wsum_full, vl);
                    vint32m1_t vout = __riscv_vnsra_wx_i32m1(vq, 0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + y * cols + x), vout, vl);

                    x += (int)vl;
                }
            }
        }
    }

    return 0;
}
