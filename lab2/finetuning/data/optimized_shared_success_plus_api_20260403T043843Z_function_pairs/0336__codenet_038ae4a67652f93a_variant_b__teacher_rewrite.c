/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0336
 * Dataset record id: teacher::codenet_038ae4a67652f93a_variant_b::grounded_direct_v1
 * sample_id: codenet_038ae4a67652f93a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void update_matrix_by_stride_neighbors(const int *src, int *dst, int rows, int cols) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            dst[row_base + c] = src[row_base + c];
        }
    }

    for (int ar = 1; ar < rows; ++ar) {
        for (int ac = 1; ac < cols; ++ac) {
            int anchor = src[ar * cols + ac];
            if (anchor == 0) {
                continue;
            }

            for (int r = ar + ar; r < rows; r += ar) {
                int row_base = r * cols;
                for (int c = ac + ac; c < cols; c += ac) {
                    int local_sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        int nbase = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            local_sum += src[nbase + nc];
                        }
                    }
                    dst[row_base + c] += anchor + local_sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_matrix_by_stride_neighbors(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v_src = __riscv_vle32_v_i32m1(src + row_base + c, vl);
            __riscv_vse32_v_i32m1(dst + row_base + c, v_src, vl);
            c += (int)vl;
        }
    }

    for (int ar = 1; ar < rows; ++ar) {
        int arow_base = ar * cols;
        for (int ac = 1; ac < cols; ++ac) {
            int anchor = src[arow_base + ac];
            if (anchor == 0) {
                continue;
            }

            ptrdiff_t c_stride_bytes = (ptrdiff_t)ac * (ptrdiff_t)sizeof(int);
            for (int r = ar + ar; r < rows; r += ar) {
                int row_base = r * cols;
                int c0 = ac + ac;

                if (r > 0 && r + 1 < rows && c0 + 1 < cols && c0 <= cols - 2) {
                    int last_c = cols - 2;
                    int count = 1 + (last_c - c0) / ac;
                    int k = 0;
                    while (k < count) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                        int c = c0 + k * ac;

                        const int *src_r0 = src + (r - 1) * cols + (c - 1);
                        const int *src_r1 = src + r * cols + (c - 1);
                        const int *src_r2 = src + (r + 1) * cols + (c - 1);

                        vint32m1_t v0 = __riscv_vlse32_v_i32m1((const int32_t *)src_r0, c_stride_bytes, vl);
                        vint32m1_t v1 = __riscv_vlse32_v_i32m1((const int32_t *)(src_r0 + 1), c_stride_bytes, vl);
                        vint32m1_t v2 = __riscv_vlse32_v_i32m1((const int32_t *)(src_r0 + 2), c_stride_bytes, vl);
                        vint32m1_t vsum01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vsum01, v2, vl);

                        v0 = __riscv_vlse32_v_i32m1((const int32_t *)src_r1, c_stride_bytes, vl);
                        v1 = __riscv_vlse32_v_i32m1((const int32_t *)(src_r1 + 1), c_stride_bytes, vl);
                        v2 = __riscv_vlse32_v_i32m1((const int32_t *)(src_r1 + 2), c_stride_bytes, vl);
                        vsum01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
                        vsum01 = __riscv_vadd_vv_i32m1(vsum01, v2, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vsum01, vl);

                        v0 = __riscv_vlse32_v_i32m1((const int32_t *)src_r2, c_stride_bytes, vl);
                        v1 = __riscv_vlse32_v_i32m1((const int32_t *)(src_r2 + 1), c_stride_bytes, vl);
                        v2 = __riscv_vlse32_v_i32m1((const int32_t *)(src_r2 + 2), c_stride_bytes, vl);
                        vsum01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
                        vsum01 = __riscv_vadd_vv_i32m1(vsum01, v2, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vsum01, vl);

                        vsum = __riscv_vadd_vx_i32m1(vsum, anchor, vl);

                        int *dst_base = dst + row_base + c;
                        vint32m1_t vdst =
                            __riscv_vlse32_v_i32m1((const int32_t *)dst_base, c_stride_bytes, vl);
                        vdst = __riscv_vadd_vv_i32m1(vdst, vsum, vl);
                        __riscv_vsse32_v_i32m1((int32_t *)dst_base, c_stride_bytes, vdst, vl);

                        k += (int)vl;
                    }

                    for (int c = c0 + count * ac; c < cols; c += ac) {
                        int local_sum = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int nr = r + dr;
                            if (nr < 0 || nr >= rows) {
                                continue;
                            }
                            int nbase = nr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int nc = c + dc;
                                if (nc < 0 || nc >= cols) {
                                    continue;
                                }
                                local_sum += src[nbase + nc];
                            }
                        }
                        dst[row_base + c] += anchor + local_sum;
                    }
                } else {
                    for (int c = c0; c < cols; c += ac) {
                        int local_sum = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int nr = r + dr;
                            if (nr < 0 || nr >= rows) {
                                continue;
                            }
                            int nbase = nr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int nc = c + dc;
                                if (nc < 0 || nc >= cols) {
                                    continue;
                                }
                                local_sum += src[nbase + nc];
                            }
                        }
                        dst[row_base + c] += anchor + local_sum;
                    }
                }
            }
        }
    }
}
