/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2036
 * Dataset record id: teacher::codenet_4969d3efb283ebaf_variant_b::grounded_direct_v1
 * sample_id: codenet_4969d3efb283ebaf_variant_b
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
void reorder_matrix_by_neighborhood(const int *src, int *dst, int rows, int cols, int passes) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        dst[i] = src[i];
    }

    if (passes < 1) {
        passes = 1;
    }

    for (int p = 0; p < passes; ++p) {
        int row_phase = p & 1;
        for (int r = 0; r < rows; ++r) {
            for (int c = row_phase; c + 1 < cols; c += 2) {
                int idx0 = r * cols + c;
                int idx1 = idx0 + 1;

                int score0 = dst[idx0];
                int score1 = dst[idx1];

                if (r > 0) {
                    score0 += dst[(r - 1) * cols + c];
                    score1 += dst[(r - 1) * cols + c + 1];
                }
                if (r + 1 < rows) {
                    score0 += dst[(r + 1) * cols + c];
                    score1 += dst[(r + 1) * cols + c + 1];
                }

                if (score0 < score1) {
                    int t = dst[idx0];
                    dst[idx0] = dst[idx1];
                    dst[idx1] = t;
                }
            }
        }

        int col_phase = (p + 1) & 1;
        for (int c = 0; c < cols; ++c) {
            for (int r = col_phase; r + 1 < rows; r += 2) {
                int idx0 = r * cols + c;
                int idx1 = (r + 1) * cols + c;

                int score0 = dst[idx0];
                int score1 = dst[idx1];

                if (c > 0) {
                    score0 += dst[r * cols + c - 1];
                    score1 += dst[(r + 1) * cols + c - 1];
                }
                if (c + 1 < cols) {
                    score0 += dst[r * cols + c + 1];
                    score1 += dst[(r + 1) * cols + c + 1];
                }

                if (score0 < score1) {
                    int t = dst[idx0];
                    dst[idx0] = dst[idx1];
                    dst[idx1] = t;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_matrix_by_neighborhood(const int *src, int *dst, int rows, int cols, int passes)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + i), v, vl);
        i += (int)vl;
    }

    if (passes < 1) {
        passes = 1;
    }

    for (int p = 0; p < passes; ++p) {
        int row_phase = p & 1;
        for (int r = 0; r < rows; ++r) {
            int c = row_phase;
            while (c + 1 < cols) {
                int pairs_remaining = (cols - c) / 2;
                size_t vl = __riscv_vsetvl_e32m1((size_t)pairs_remaining);
                int base = r * cols + c;

                vint32m1x2_t vpair = __riscv_vlseg2e32_v_i32m1x2((const int32_t *)(dst + base), vl);
                vint32m1_t va = vpair.__val[0];
                vint32m1_t vb = vpair.__val[1];

                vint32m1_t score0 = va;
                vint32m1_t score1 = vb;

                if (r > 0) {
                    vint32m1x2_t vup =
                        __riscv_vlseg2e32_v_i32m1x2((const int32_t *)(dst + (r - 1) * cols + c), vl);
                    score0 = __riscv_vadd_vv_i32m1(score0, vup.__val[0], vl);
                    score1 = __riscv_vadd_vv_i32m1(score1, vup.__val[1], vl);
                }
                if (r + 1 < rows) {
                    vint32m1x2_t vdown =
                        __riscv_vlseg2e32_v_i32m1x2((const int32_t *)(dst + (r + 1) * cols + c), vl);
                    score0 = __riscv_vadd_vv_i32m1(score0, vdown.__val[0], vl);
                    score1 = __riscv_vadd_vv_i32m1(score1, vdown.__val[1], vl);
                }

                vbool32_t do_swap = __riscv_vmslt_vv_i32m1_b32(score0, score1, vl);
                vint32m1_t va_new = __riscv_vmerge_vvm_i32m1(va, vb, do_swap, vl);
                vint32m1_t vb_new = __riscv_vmerge_vvm_i32m1(vb, va, do_swap, vl);

                vint32m1x2_t vout;
                vout.__val[0] = va_new;
                vout.__val[1] = vb_new;
                __riscv_vsseg2e32_v_i32m1x2((int32_t *)(dst + base), vout, vl);

                c += (int)(vl * 2);
            }
        }

        int col_phase = (p + 1) & 1;
        ptrdiff_t pair_stride_bytes = (ptrdiff_t)(2 * cols) * (ptrdiff_t)sizeof(int32_t);
        for (int c = 0; c < cols; ++c) {
            int r = col_phase;
            while (r + 1 < rows) {
                int pairs_remaining = (rows - r) / 2;
                size_t vl = __riscv_vsetvl_e32m1((size_t)pairs_remaining);

                int idx0 = r * cols + c;
                int idx1 = idx0 + cols;

                int32_t *p0 = (int32_t *)(dst + idx0);
                int32_t *p1 = (int32_t *)(dst + idx1);

                vint32m1_t v0 = __riscv_vlse32_v_i32m1(p0, pair_stride_bytes, vl);
                vint32m1_t v1 = __riscv_vlse32_v_i32m1(p1, pair_stride_bytes, vl);

                vint32m1_t score0 = v0;
                vint32m1_t score1 = v1;

                if (c > 0) {
                    vint32m1_t left0 = __riscv_vlse32_v_i32m1(p0 - 1, pair_stride_bytes, vl);
                    vint32m1_t left1 = __riscv_vlse32_v_i32m1(p1 - 1, pair_stride_bytes, vl);
                    score0 = __riscv_vadd_vv_i32m1(score0, left0, vl);
                    score1 = __riscv_vadd_vv_i32m1(score1, left1, vl);
                }
                if (c + 1 < cols) {
                    vint32m1_t right0 = __riscv_vlse32_v_i32m1(p0 + 1, pair_stride_bytes, vl);
                    vint32m1_t right1 = __riscv_vlse32_v_i32m1(p1 + 1, pair_stride_bytes, vl);
                    score0 = __riscv_vadd_vv_i32m1(score0, right0, vl);
                    score1 = __riscv_vadd_vv_i32m1(score1, right1, vl);
                }

                vbool32_t do_swap = __riscv_vmslt_vv_i32m1_b32(score0, score1, vl);
                vint32m1_t out0 = __riscv_vmerge_vvm_i32m1(v0, v1, do_swap, vl);
                vint32m1_t out1 = __riscv_vmerge_vvm_i32m1(v1, v0, do_swap, vl);

                __riscv_vsse32_v_i32m1(p0, pair_stride_bytes, out0, vl);
                __riscv_vsse32_v_i32m1(p1, pair_stride_bytes, out1, vl);

                r += (int)(vl * 2);
            }
        }
    }
}
