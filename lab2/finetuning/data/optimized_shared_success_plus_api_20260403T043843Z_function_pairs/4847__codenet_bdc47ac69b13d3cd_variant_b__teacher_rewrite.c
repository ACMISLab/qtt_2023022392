/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4847
 * Dataset record id: teacher::codenet_bdc47ac69b13d3cd_variant_b::grounded_direct_v1
 * sample_id: codenet_bdc47ac69b13d3cd_variant_b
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
void block_stencil_fold(const float *src, float *dst, int rows, int cols, const unsigned int h[8], const unsigned int iv[8], const unsigned int t[2])
{
    unsigned int v[16];
    int i = 0;

    if (src == 0 || dst == 0 || h == 0 || iv == 0 || t == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (; i < 8; ++i) {
        v[i] = h[i];
    }
    for (; i < 16; ++i) {
        v[i] = iv[i - 8];
    }

    v[12] ^= t[0];
    v[13] ^= t[1];

    for (int rb = 0; rb < rows; rb += 4) {
        int r_end = rb + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += 4) {
            int c_end = cb + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                int row_off = r * cols;
                for (int c = cb; c < c_end; ++c) {
                    int idx = row_off + c;
                    float acc = src[idx] * 4.0f;
                    int weight = 4;

                    if (r > 0) {
                        acc += src[idx - cols];
                        ++weight;
                    }
                    if (r + 1 < rows) {
                        acc += src[idx + cols];
                        ++weight;
                    }
                    if (c > 0) {
                        acc += src[idx - 1];
                        ++weight;
                    }
                    if (c + 1 < cols) {
                        acc += src[idx + 1];
                        ++weight;
                    }

                    {
                        unsigned int mix = v[(r + c + rb + cb) & 15] ^ v[(r * 3 + c * 5) & 15];
                        float bias = (float)((int)(mix & 15) - 7) * 0.0078125f;
                        dst[idx] = acc / (float)weight + bias;
                    }
                }
            }

            {
                unsigned int lane = (unsigned int)(((rb >> 2) + (cb >> 2)) & 15);
                v[lane] ^= (unsigned int)(rb * 131 + cb * 17) + t[(lane >> 1) & 1];
                v[(lane + 5) & 15] += v[lane] ^ (unsigned int)(rows + cols);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_stencil_fold(const float *src, float *dst, int rows, int cols, const unsigned int h[8], const unsigned int iv[8], const unsigned int t[2])
{
    unsigned int v[16];
    int i = 0;

    if (src == 0 || dst == 0 || h == 0 || iv == 0 || t == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (; i < 8; ++i) {
        v[i] = h[i];
    }
    for (; i < 16; ++i) {
        v[i] = iv[i - 8];
    }

    v[12] ^= t[0];
    v[13] ^= t[1];

    for (int rb = 0; rb < rows; rb += 4) {
        int r_end = rb + 4;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += 4) {
            int c_end = cb + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                int row_off = r * cols;

                if (src != dst) {
                    int vec_start = cb;
                    int vec_end = c_end;
                    if (vec_start < 1) {
                        vec_start = 1;
                    }
                    if (vec_end > cols - 1) {
                        vec_end = cols - 1;
                    }

                    for (int c = cb; c < vec_start; ++c) {
                        int idx = row_off + c;
                        float acc = src[idx] * 4.0f;
                        int weight = 4;

                        if (r > 0) {
                            acc += src[idx - cols];
                            ++weight;
                        }
                        if (r + 1 < rows) {
                            acc += src[idx + cols];
                            ++weight;
                        }
                        if (c > 0) {
                            acc += src[idx - 1];
                            ++weight;
                        }
                        if (c + 1 < cols) {
                            acc += src[idx + 1];
                            ++weight;
                        }

                        {
                            unsigned int mix = v[(r + c + rb + cb) & 15] ^ v[(r * 3 + c * 5) & 15];
                            float bias = (float)((int)(mix & 15) - 7) * 0.0078125f;
                            dst[idx] = acc / (float)weight + bias;
                        }
                    }

                    int c = vec_start;
                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
                        int idx = row_off + c;
                        vfloat32m1_t accv = __riscv_vle32_v_f32m1(src + idx, vl);
                        accv = __riscv_vfmul_vf_f32m1(accv, 4.0f, vl);

                        int weight = 6;
                        if (r > 0) {
                            vfloat32m1_t upv = __riscv_vle32_v_f32m1(src + idx - cols, vl);
                            accv = __riscv_vfadd_vv_f32m1(accv, upv, vl);
                            ++weight;
                        }
                        if (r + 1 < rows) {
                            vfloat32m1_t dnv = __riscv_vle32_v_f32m1(src + idx + cols, vl);
                            accv = __riscv_vfadd_vv_f32m1(accv, dnv, vl);
                            ++weight;
                        }

                        {
                            vfloat32m1_t lfv = __riscv_vle32_v_f32m1(src + idx - 1, vl);
                            vfloat32m1_t rtv = __riscv_vle32_v_f32m1(src + idx + 1, vl);
                            accv = __riscv_vfadd_vv_f32m1(accv, lfv, vl);
                            accv = __riscv_vfadd_vv_f32m1(accv, rtv, vl);
                        }

                        accv = __riscv_vfdiv_vf_f32m1(accv, (float)weight, vl);

                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        vuint32m1_t cvec = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);

                        uint32_t base_a = (uint32_t)(r + rb + cb);
                        vuint32m1_t aidx = __riscv_vand_vx_u32m1(__riscv_vadd_vx_u32m1(cvec, base_a, vl), 15,
                                                                vl);

                        uint32_t base_b = (uint32_t)(r * 3);
                        vuint32m1_t bidx =
                            __riscv_vand_vx_u32m1(__riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(cvec, 5, vl), base_b, vl),
                                                 15, vl);

                        vuint32m1_t off_a = __riscv_vsll_vx_u32m1(aidx, 2, vl);
                        vuint32m1_t off_b = __riscv_vsll_vx_u32m1(bidx, 2, vl);

                        const uint32_t *vbase = (const uint32_t *)v;
                        vuint32m1_t mix = __riscv_vxor_vv_u32m1(__riscv_vluxei32_v_u32m1(vbase, off_a, vl),
                                                               __riscv_vluxei32_v_u32m1(vbase, off_b, vl), vl);

                        vuint32m1_t mix_low = __riscv_vand_vx_u32m1(mix, 15, vl);
                        vfloat32m1_t bias = __riscv_vfmul_vf_f32m1(
                            __riscv_vfsub_vf_f32m1(__riscv_vfcvt_f_xu_v_f32m1(mix_low, vl), 7.0f, vl), 0.0078125f,
                            vl);

                        vfloat32m1_t outv = __riscv_vfadd_vv_f32m1(accv, bias, vl);
                        __riscv_vse32_v_f32m1(dst + idx, outv, vl);

                        c += (int)vl;
                    }

                    for (; c < c_end; ++c) {
                        int idx = row_off + c;
                        float acc = src[idx] * 4.0f;
                        int weight = 4;

                        if (r > 0) {
                            acc += src[idx - cols];
                            ++weight;
                        }
                        if (r + 1 < rows) {
                            acc += src[idx + cols];
                            ++weight;
                        }
                        if (c > 0) {
                            acc += src[idx - 1];
                            ++weight;
                        }
                        if (c + 1 < cols) {
                            acc += src[idx + 1];
                            ++weight;
                        }

                        {
                            unsigned int mix = v[(r + c + rb + cb) & 15] ^ v[(r * 3 + c * 5) & 15];
                            float bias = (float)((int)(mix & 15) - 7) * 0.0078125f;
                            dst[idx] = acc / (float)weight + bias;
                        }
                    }
                } else {
                    for (int c = cb; c < c_end; ++c) {
                        int idx = row_off + c;
                        float acc = src[idx] * 4.0f;
                        int weight = 4;

                        if (r > 0) {
                            acc += src[idx - cols];
                            ++weight;
                        }
                        if (r + 1 < rows) {
                            acc += src[idx + cols];
                            ++weight;
                        }
                        if (c > 0) {
                            acc += src[idx - 1];
                            ++weight;
                        }
                        if (c + 1 < cols) {
                            acc += src[idx + 1];
                            ++weight;
                        }

                        {
                            unsigned int mix = v[(r + c + rb + cb) & 15] ^ v[(r * 3 + c * 5) & 15];
                            float bias = (float)((int)(mix & 15) - 7) * 0.0078125f;
                            dst[idx] = acc / (float)weight + bias;
                        }
                    }
                }
            }

            {
                unsigned int lane = (unsigned int)(((rb >> 2) + (cb >> 2)) & 15);
                v[lane] ^= (unsigned int)(rb * 131 + cb * 17) + t[(lane >> 1) & 1];
                v[(lane + 5) & 15] += v[lane] ^ (unsigned int)(rows + cols);
            }
        }
    }
}
