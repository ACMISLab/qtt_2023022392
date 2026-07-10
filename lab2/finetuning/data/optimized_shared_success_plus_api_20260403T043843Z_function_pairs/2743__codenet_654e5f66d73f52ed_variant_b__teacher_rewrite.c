/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2743
 * Dataset record id: teacher::codenet_654e5f66d73f52ed_variant_b::grounded_direct_v1
 * sample_id: codenet_654e5f66d73f52ed_variant_b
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
void block_redirect_stencil(const float *src, float *dst, int rows, int cols, int block_size, float carry) {
    if (!src || !dst || rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    if (carry < 0.0f) {
        carry = 0.0f;
    } else if (carry > 1.0f) {
        carry = 1.0f;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        dst[i] = 0.0f;
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            int bh = r_end - br;
            int bw = c_end - bc;

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;

                for (int c = bc; c < c_end; ++c) {
                    float sum = 0.0f;
                    int cnt = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        int nbase = rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[nbase + cc];
                            ++cnt;
                        }
                    }

                    float center = src[row_base + c];
                    float smooth = sum / (float)cnt;

                    int redirect_r = br + ((c - bc) % bh);
                    int redirect_c = bc + ((r - br) % bw);

                    dst[redirect_r * cols + redirect_c] += center * (1.0f - carry);
                    dst[row_base + c] += smooth * carry;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_redirect_stencil(const float *src, float *dst, int rows, int cols, int block_size, float carry)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    if (carry < 0.0f) {
        carry = 0.0f;
    } else if (carry > 1.0f) {
        carry = 1.0f;
    }

    float redirect_factor = 1.0f - carry;
    float smooth_factor = carry * (1.0f / 9.0f);

    {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(dst + i, vz, vl);
            i += (int)vl;
        }
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            int bh = r_end - br;
            int bw = c_end - bc;

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;

                if (r > 0 && r < rows - 1) {
                    int c_vec_start = bc < 1 ? 1 : bc;
                    int c_vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                    for (int c = bc; c < c_vec_start; ++c) {
                        float sum = 0.0f;
                        int cnt = 0;

                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            int nbase = rr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }
                                sum += src[nbase + cc];
                                ++cnt;
                            }
                        }

                        float center = src[row_base + c];
                        float smooth = sum / (float)cnt;
                        int redirect_r = br + ((c - bc) % bh);
                        int redirect_c = bc + ((r - br) % bw);

                        dst[redirect_r * cols + redirect_c] += center * (1.0f - carry);
                        dst[row_base + c] += smooth * carry;
                    }

                    int c = c_vec_start;
                    while (c < c_vec_end) {
                        size_t remaining = (size_t)(c_vec_end - c);
                        size_t desired = remaining;
                        if (desired > (size_t)bh) {
                            desired = (size_t)bh;
                        }
                        size_t vl = __riscv_vsetvl_e32m1(desired);

                        const float *row_m1 = src + (r - 1) * cols;
                        const float *row_0 = src + r * cols;
                        const float *row_p1 = src + (r + 1) * cols;

                        vfloat32m1_t a0 = __riscv_vle32_v_f32m1(row_m1 + c - 1, vl);
                        vfloat32m1_t a1 = __riscv_vle32_v_f32m1(row_m1 + c, vl);
                        vfloat32m1_t a2 = __riscv_vle32_v_f32m1(row_m1 + c + 1, vl);

                        vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row_0 + c - 1, vl);
                        vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row_0 + c, vl);
                        vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row_0 + c + 1, vl);

                        vfloat32m1_t d0 = __riscv_vle32_v_f32m1(row_p1 + c - 1, vl);
                        vfloat32m1_t d1 = __riscv_vle32_v_f32m1(row_p1 + c, vl);
                        vfloat32m1_t d2 = __riscv_vle32_v_f32m1(row_p1 + c + 1, vl);

                        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(a0, a1, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, a2, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, d0, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, d1, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, d2, vl);

                        vfloat32m1_t smooth_scaled = __riscv_vfmul_vf_f32m1(sum, smooth_factor, vl);
                        vfloat32m1_t redirect_scaled = __riscv_vfmul_vf_f32m1(b1, redirect_factor, vl);

                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        vuint32m1_t off = __riscv_vadd_vx_u32m1(vid, (unsigned int)(c - bc), vl);
                        vuint32m1_t mod = __riscv_vremu_vx_u32m1(off, (unsigned int)bh, vl);
                        vuint32m1_t rr = __riscv_vadd_vx_u32m1(mod, (unsigned int)br, vl);

                        int redirect_c = bc + ((r - br) % bw);
                        vuint32m1_t idx_elem = __riscv_vmul_vx_u32m1(rr, (unsigned int)cols, vl);
                        idx_elem = __riscv_vadd_vx_u32m1(idx_elem, (unsigned int)redirect_c, vl);
                        vuint32m1_t idx_bytes = __riscv_vmul_vx_u32m1(idx_elem, 4u, vl);

                        vfloat32m1_t dst_red = __riscv_vluxei32_v_f32m1(dst, idx_bytes, vl);
                        dst_red = __riscv_vfadd_vv_f32m1(dst_red, redirect_scaled, vl);
                        __riscv_vsuxei32_v_f32m1(dst, idx_bytes, dst_red, vl);

                        vfloat32m1_t dst_row = __riscv_vle32_v_f32m1(dst + row_base + c, vl);
                        dst_row = __riscv_vfadd_vv_f32m1(dst_row, smooth_scaled, vl);
                        __riscv_vse32_v_f32m1(dst + row_base + c, dst_row, vl);

                        c += (int)vl;
                    }

                    for (int c2 = c_vec_end; c2 < c_end; ++c2) {
                        float sum = 0.0f;
                        int cnt = 0;

                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            int nbase = rr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c2 + dc;
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }
                                sum += src[nbase + cc];
                                ++cnt;
                            }
                        }

                        float center = src[row_base + c2];
                        float smooth = sum / (float)cnt;
                        int redirect_r = br + ((c2 - bc) % bh);
                        int redirect_c = bc + ((r - br) % bw);

                        dst[redirect_r * cols + redirect_c] += center * (1.0f - carry);
                        dst[row_base + c2] += smooth * carry;
                    }
                } else {
                    for (int c = bc; c < c_end; ++c) {
                        float sum = 0.0f;
                        int cnt = 0;

                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            int nbase = rr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }
                                sum += src[nbase + cc];
                                ++cnt;
                            }
                        }

                        float center = src[row_base + c];
                        float smooth = sum / (float)cnt;
                        int redirect_r = br + ((c - bc) % bh);
                        int redirect_c = bc + ((r - br) % bw);

                        dst[redirect_r * cols + redirect_c] += center * (1.0f - carry);
                        dst[row_base + c] += smooth * carry;
                    }
                }
            }
        }
    }
}
