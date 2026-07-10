/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5104
 * Dataset record id: teacher::codenet_c844d8cbf65db2ca_variant_b::grounded_direct_v1
 * sample_id: codenet_c844d8cbf65db2ca_variant_b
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
void neighborhood_rank_blend(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;
        for (int c = 0; c < cols; ++c) {
            dst[row_off + c] = src[row_off + c];
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int window[9];
            int k = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    window[k++] = src[base + dc];
                }
            }

            for (int pass = 0; pass < 9; ++pass) {
                int start = pass & 1;
                for (int j = start; j + 1 < 9; j += 2) {
                    if (window[j] > window[j + 1]) {
                        int t = window[j];
                        window[j] = window[j + 1];
                        window[j + 1] = t;
                    }
                }
            }

            int idx = r * cols + c;
            int median = window[4];
            int spread = window[7] - window[1];
            long long acc = (long long)src[idx] * 2 + median + spread;
            dst[idx] = (int)(acc / 4);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_rank_blend(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *srow = src + (size_t)r * (size_t)cols;
        int *drow = dst + (size_t)r * (size_t)cols;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vsrc = __riscv_vle32_v_i32m1(srow + c, vl);
            __riscv_vse32_v_i32m1(drow + c, vsrc, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    const int last_col = cols - 1;
    for (int r = 1; r < rows - 1; ++r) {
        const int *top = src + (size_t)(r - 1) * (size_t)cols;
        const int *mid = src + (size_t)r * (size_t)cols;
        const int *bot = src + (size_t)(r + 1) * (size_t)cols;
        int *drow = dst + (size_t)r * (size_t)cols;

        int c = 1;
        while (c < last_col) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(last_col - c));

            const int *tp = top + c - 1;
            const int *mp = mid + c - 1;
            const int *bp = bot + c - 1;

            vint32m1_t w0 = __riscv_vle32_v_i32m1(tp, vl);
            vint32m1_t w1 = __riscv_vle32_v_i32m1(tp + 1, vl);
            vint32m1_t w2 = __riscv_vle32_v_i32m1(tp + 2, vl);

            vint32m1_t w3 = __riscv_vle32_v_i32m1(mp, vl);
            vint32m1_t w4 = __riscv_vle32_v_i32m1(mp + 1, vl);
            vint32m1_t w5 = __riscv_vle32_v_i32m1(mp + 2, vl);

            vint32m1_t w6 = __riscv_vle32_v_i32m1(bp, vl);
            vint32m1_t w7 = __riscv_vle32_v_i32m1(bp + 1, vl);
            vint32m1_t w8 = __riscv_vle32_v_i32m1(bp + 2, vl);

            const vint32m1_t vcenter = w4;

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w2, w3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w2, w3, vl);
                w2 = mn;
                w3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w4, w5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w4, w5, vl);
                w4 = mn;
                w5 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w6, w7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w6, w7, vl);
                w6 = mn;
                w7 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w1, w2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w1, w2, vl);
                w1 = mn;
                w2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w3, w4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w3, w4, vl);
                w3 = mn;
                w4 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w5, w6, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w5, w6, vl);
                w5 = mn;
                w6 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w7, w8, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w7, w8, vl);
                w7 = mn;
                w8 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w2, w3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w2, w3, vl);
                w2 = mn;
                w3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w4, w5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w4, w5, vl);
                w4 = mn;
                w5 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w6, w7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w6, w7, vl);
                w6 = mn;
                w7 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w1, w2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w1, w2, vl);
                w1 = mn;
                w2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w3, w4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w3, w4, vl);
                w3 = mn;
                w4 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w5, w6, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w5, w6, vl);
                w5 = mn;
                w6 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w7, w8, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w7, w8, vl);
                w7 = mn;
                w8 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w2, w3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w2, w3, vl);
                w2 = mn;
                w3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w4, w5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w4, w5, vl);
                w4 = mn;
                w5 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w6, w7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w6, w7, vl);
                w6 = mn;
                w7 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w1, w2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w1, w2, vl);
                w1 = mn;
                w2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w3, w4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w3, w4, vl);
                w3 = mn;
                w4 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w5, w6, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w5, w6, vl);
                w5 = mn;
                w6 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w7, w8, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w7, w8, vl);
                w7 = mn;
                w8 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w2, w3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w2, w3, vl);
                w2 = mn;
                w3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w4, w5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w4, w5, vl);
                w4 = mn;
                w5 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w6, w7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w6, w7, vl);
                w6 = mn;
                w7 = mx;
            }

            vint32m1_t vspread = __riscv_vsub_vv_i32m1(w7, w1, vl);
            vint32m1_t vacc = __riscv_vadd_vv_i32m1(vcenter, vcenter, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, w4, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vspread, vl);

            vint32m1_t q = __riscv_vsra_vx_i32m1(vacc, 2, vl);
            vint32m1_t rem = __riscv_vand_vx_i32m1(vacc, 3, vl);
            vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vacc, 0, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(rem, 0, vl);
            vbool32_t add = __riscv_vmand_mm_b32(neg, nz, vl);
            q = __riscv_vadd_vx_i32m1_m(add, q, 1, vl);

            __riscv_vse32_v_i32m1(drow + c, q, vl);
            c += (int)vl;
        }
    }
}
