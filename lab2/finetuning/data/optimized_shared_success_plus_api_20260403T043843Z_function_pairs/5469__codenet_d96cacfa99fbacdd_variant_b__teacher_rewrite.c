/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5469
 * Dataset record id: teacher::codenet_d96cacfa99fbacdd_variant_b::grounded_direct_v1
 * sample_id: codenet_d96cacfa99fbacdd_variant_b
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
void block_gcd_normalize_2d(const int *src, int rows, int cols, int src_stride,
                            int block_h, int block_w, int *dst, int dst_stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 ||
        src_stride < cols || dst_stride < cols ||
        block_h <= 0 || block_w <= 0) {
        return;
    }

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

            long long sum = 0;
            unsigned int g = 0U;

            for (int r = br; r < r_end; ++r) {
                const int *row = src + r * src_stride;
                for (int c = bc; c < c_end; ++c) {
                    int v = row[c];
                    sum += v;

                    unsigned int av = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    if (av == 0U) {
                        continue;
                    }
                    if (g == 0U) {
                        g = av;
                        continue;
                    }

                    unsigned int a = g;
                    unsigned int b = av;
                    for (;;) {
                        if (a > b) {
                            a %= b;
                            if (a == 0U) {
                                g = b;
                                break;
                            }
                        } else {
                            b %= a;
                            if (b == 0U) {
                                g = a;
                                break;
                            }
                        }
                    }
                }
            }

            int normalized = (g == 0U) ? 0 : (int)(sum / (long long)g);

            for (int r = br; r < r_end; ++r) {
                int *out_row = dst + r * dst_stride;
                for (int c = bc; c < c_end; ++c) {
                    out_row[c] = normalized;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_gcd_normalize_2d(const int *src, int rows, int cols, int src_stride, int block_h, int block_w, int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || block_h <= 0 || block_w <= 0) {
        return;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m1_t vzero64_1 = __riscv_vmv_v_x_i64m1(0, 1);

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

            int width = c_end - bc;
            unsigned int g = 0U;

            for (int r = br; r < r_end; ++r) {
                const int *row = src + r * src_stride + bc;
                for (int c = 0; c < width; ++c) {
                    int v = row[c];
                    unsigned int av = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    if (av == 0U) {
                        continue;
                    }
                    if (g == 0U) {
                        g = av;
                        continue;
                    }

                    unsigned int a = g;
                    unsigned int b = av;
                    for (;;) {
                        if (a > b) {
                            a %= b;
                            if (a == 0U) {
                                g = b;
                                break;
                            }
                        } else {
                            b %= a;
                            if (b == 0U) {
                                g = a;
                                break;
                            }
                        }
                    }
                }
            }

            vint64m2_t vsum = vzero64;

            for (int r = br; r < r_end; ++r) {
                const int32_t *row_ptr = (const int32_t *)(src + r * src_stride + bc);

                for (int c = 0; c < width; c += (int)vlmax) {
                    int rem = width - c;
                    vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)rem, vlmax);

                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m, row_ptr + c, vlmax);
                    v = __riscv_vmerge_vvm_i32m1(vzero32, v, m, vlmax);

                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vlmax);
                    vsum = __riscv_vadd_vv_i64m2(vsum, v64, vlmax);
                }
            }

            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64_1, vlmax);
            int64_t sum = 0;
            __riscv_vse64_v_i64m1(&sum, vred, 1);

            int normalized = (g == 0U) ? 0 : (int)(sum / (long long)g);

            for (int r = br; r < r_end; ++r) {
                int *out_ptr = dst + r * dst_stride + bc;
                int remaining = width;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vnorm = __riscv_vmv_v_x_i32m1(normalized, vl);
                    __riscv_vse32_v_i32m1((int32_t *)out_ptr, vnorm, vl);
                    out_ptr += (int)vl;
                    remaining -= (int)vl;
                }
            }
        }
    }
}
