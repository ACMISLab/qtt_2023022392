/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4038
 * Dataset record id: teacher::codenet_9b9c6eec9fd450a1_variant_b::grounded_direct_v1
 * sample_id: codenet_9b9c6eec9fd450a1_variant_b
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
int accumulate_with_marker_fallback(const int *src, int *dst, int rows, int cols, int marker) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int fallback_count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int has_marker = 0;
            int sum = 0;
            int center_idx = r * cols + c;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int row_offset = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = src[row_offset + cc];
                    if (v == marker) {
                        has_marker = 1;
                    }

                    if (dr != 0 || dc != 0) {
                        sum += v;
                    }
                }
            }

            if (!has_marker) {
                sum += src[center_idx];
                ++fallback_count;
            }

            dst[center_idx] = sum;
        }
    }

    return fallback_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_with_marker_fallback(const int *src, int *dst, int rows, int cols, int marker)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int fallback_count = 0;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int has_marker = 0;
                int sum = 0;
                int center_idx = r * cols + c;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_offset = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int v = src[row_offset + cc];
                        if (v == marker) {
                            has_marker = 1;
                        }
                        if (dr != 0 || dc != 0) {
                            sum += v;
                        }
                    }
                }

                if (!has_marker) {
                    sum += src[center_idx];
                    ++fallback_count;
                }

                dst[center_idx] = sum;
            }
        }
        return fallback_count;
    }

    for (int c = 0; c < cols; ++c) {
        int has_marker = 0;
        int sum = 0;
        int center_idx = c;

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            int row_offset = rr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int v = src[row_offset + cc];
                if (v == marker) {
                    has_marker = 1;
                }
                if (dr != 0 || dc != 0) {
                    sum += v;
                }
            }
        }

        if (!has_marker) {
            sum += src[center_idx];
            ++fallback_count;
        }

        dst[center_idx] = sum;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vfb = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int has_marker = 0;
            int sum = 0;
            int center_idx = r * cols;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_offset = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = src[row_offset + cc];
                    if (v == marker) {
                        has_marker = 1;
                    }
                    if (dr != 0 || dc != 0) {
                        sum += v;
                    }
                }
            }

            if (!has_marker) {
                sum += src[center_idx];
                ++fallback_count;
            }

            dst[center_idx] = sum;
        }

        int c = 1;
        const int *row_up = src + (r - 1) * cols;
        const int *row_mid = src + r * cols;
        const int *row_dn = src + (r + 1) * cols;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t v_up_l = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c - 1), vl);
            vint32m1_t v_up_m = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
            vint32m1_t v_up_r = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c + 1), vl);
            vint32m1_t v_md_l = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c - 1), vl);
            vint32m1_t v_md_m = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c), vl);
            vint32m1_t v_md_r = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c + 1), vl);
            vint32m1_t v_dn_l = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c - 1), vl);
            vint32m1_t v_dn_m = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
            vint32m1_t v_dn_r = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c + 1), vl);

            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_up_l, v_up_m, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up_r, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_md_l, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_md_r, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn_l, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn_m, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn_r, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vhas = __riscv_vmv_v_x_i32m1(0, vl);

            vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(v_up_l, marker, vl);
            vhas = __riscv_vadd_vv_i32m1(vhas, __riscv_vmerge_vxm_i32m1(vzero, 1, m0, vl), vl);
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(v_up_m, marker, vl);
            vhas = __riscv_vadd_vv_i32m1(vhas, __riscv_vmerge_vxm_i32m1(vzero, 1, m1, vl), vl);
            vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(v_up_r, marker, vl);
            vhas = __riscv_vadd_vv_i32m1(vhas, __riscv_vmerge_vxm_i32m1(vzero, 1, m2, vl), vl);
            vbool32_t m3 = __riscv_vmseq_vx_i32m1_b32(v_md_l, marker, vl);
            vhas = __riscv_vadd_vv_i32m1(vhas, __riscv_vmerge_vxm_i32m1(vzero, 1, m3, vl), vl);
            vbool32_t m4 = __riscv_vmseq_vx_i32m1_b32(v_md_m, marker, vl);
            vhas = __riscv_vadd_vv_i32m1(vhas, __riscv_vmerge_vxm_i32m1(vzero, 1, m4, vl), vl);
            vbool32_t m5 = __riscv_vmseq_vx_i32m1_b32(v_md_r, marker, vl);
            vhas = __riscv_vadd_vv_i32m1(vhas, __riscv_vmerge_vxm_i32m1(vzero, 1, m5, vl), vl);
            vbool32_t m6 = __riscv_vmseq_vx_i32m1_b32(v_dn_l, marker, vl);
            vhas = __riscv_vadd_vv_i32m1(vhas, __riscv_vmerge_vxm_i32m1(vzero, 1, m6, vl), vl);
            vbool32_t m7 = __riscv_vmseq_vx_i32m1_b32(v_dn_m, marker, vl);
            vhas = __riscv_vadd_vv_i32m1(vhas, __riscv_vmerge_vxm_i32m1(vzero, 1, m7, vl), vl);
            vbool32_t m8 = __riscv_vmseq_vx_i32m1_b32(v_dn_r, marker, vl);
            vhas = __riscv_vadd_vv_i32m1(vhas, __riscv_vmerge_vxm_i32m1(vzero, 1, m8, vl), vl);

            vbool32_t mfallback = __riscv_vmseq_vx_i32m1_b32(vhas, 0, vl);
            v_sum = __riscv_vadd_vv_i32m1_m(mfallback, v_sum, v_md_m, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + c), v_sum, vl);

            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vfb = __riscv_vadd_vv_i32m1_m(mfallback, vfb, vone, vl);

            c += (int)vl;
        }

        {
            int c_right = cols - 1;
            int has_marker = 0;
            int sum = 0;
            int center_idx = r * cols + c_right;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_offset = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_right + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = src[row_offset + cc];
                    if (v == marker) {
                        has_marker = 1;
                    }
                    if (dr != 0 || dc != 0) {
                        sum += v;
                    }
                }
            }

            if (!has_marker) {
                sum += src[center_idx];
                ++fallback_count;
            }

            dst[center_idx] = sum;
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int has_marker = 0;
            int sum = 0;
            int center_idx = r * cols + c;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_offset = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = src[row_offset + cc];
                    if (v == marker) {
                        has_marker = 1;
                    }
                    if (dr != 0 || dc != 0) {
                        sum += v;
                    }
                }
            }

            if (!has_marker) {
                sum += src[center_idx];
                ++fallback_count;
            }

            dst[center_idx] = sum;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vfb, vzero, vlmax);
    int32_t fb_buf[1];
    __riscv_vse32_v_i32m1(fb_buf, vred, 1);
    fallback_count += (int)fb_buf[0];

    return fallback_count;
}
