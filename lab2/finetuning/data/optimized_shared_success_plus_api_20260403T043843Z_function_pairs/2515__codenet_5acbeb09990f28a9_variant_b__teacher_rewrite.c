/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2515
 * Dataset record id: teacher::codenet_5acbeb09990f28a9_variant_b::grounded_direct_v1
 * sample_id: codenet_5acbeb09990f28a9_variant_b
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
int max_cross_neighborhood_path(const int *mat, int rows, int cols, int stride, int *dp) {
    if (!mat || !dp || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    const int notCalculated = -2147483647;
    for (int i = 0; i < rows * cols; ++i) {
        dp[i] = notCalculated;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int score = mat[r * stride + c];
            if (r > 0) {
                score += mat[(r - 1) * stride + c];
            }
            if (r + 1 < rows) {
                score += mat[(r + 1) * stride + c];
            }
            if (c > 0) {
                score += mat[r * stride + (c - 1)];
            }
            if (c + 1 < cols) {
                score += mat[r * stride + (c + 1)];
            }

            int idx = r * cols + c;
            if (r == 0 && c == 0) {
                dp[idx] = score;
                continue;
            }

            int best = notCalculated;
            if (r > 0) {
                int from_up = dp[(r - 1) * cols + c];
                if (from_up != notCalculated) {
                    best = from_up + score;
                }
            }
            if (c > 0) {
                int from_left = dp[r * cols + (c - 1)];
                if (from_left != notCalculated) {
                    int cand = from_left + score;
                    if (cand > best) {
                        best = cand;
                    }
                }
            }

            dp[idx] = best;
        }
    }

    return dp[(rows - 1) * cols + (cols - 1)];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_cross_neighborhood_path(const int *mat, int rows, int cols, int stride, int *dp)
{
    if (!mat || !dp || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    const int notCalculated = -2147483647;
    int total = rows * cols;
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1(notCalculated, vl);
        __riscv_vse32_v_i32m1(dp + i, vfill, vl);
        i += (int)vl;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row = mat + (ptrdiff_t)r * (ptrdiff_t)stride;
        const int *up = (r > 0) ? (row - stride) : (const int *)0;
        const int *down = (r + 1 < rows) ? (row + stride) : (const int *)0;

        int *dp_row = dp + (ptrdiff_t)r * (ptrdiff_t)cols;
        const int *dp_up = (r > 0) ? (dp_row - cols) : (const int *)0;

        if (r == 0) {
            int running = 0;
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

                vint32m1_t v = __riscv_vle32_v_i32m1(row + c, vl);
                int left = (c > 0) ? row[c - 1] : 0;
                int right = (c + (int)vl < cols) ? row[c + (int)vl] : 0;
                vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(v, left, vl);
                vint32m1_t vright = __riscv_vslide1down_vx_i32m1(v, right, vl);

                vint32m1_t vscore = __riscv_vadd_vv_i32m1(v, vleft, vl);
                vscore = __riscv_vadd_vv_i32m1(vscore, vright, vl);
                if (down) {
                    vint32m1_t vdown = __riscv_vle32_v_i32m1(down + c, vl);
                    vscore = __riscv_vadd_vv_i32m1(vscore, vdown, vl);
                }

                vint32m1_t scan = vscore;
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                for (size_t off = 1; off < vl; off <<= 1) {
                    vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, scan, off, vl);
                    scan = __riscv_vadd_vv_i32m1(scan, shifted, vl);
                }

                vint32m1_t vdp = __riscv_vadd_vx_i32m1(scan, running, vl);
                __riscv_vse32_v_i32m1(dp_row + c, vdp, vl);
                running =
                    __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vdp, vl - 1, vl));
                c += (int)vl;
            }
            continue;
        }

        int score0 = row[0];
        if (cols > 1) {
            score0 += row[1];
        }
        score0 += up[0];
        if (down) {
            score0 += down[0];
        }
        dp_row[0] = dp_up[0] + score0;

        int left_val = dp_row[0];
        for (int c = 1; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t v = __riscv_vle32_v_i32m1(row + c, vl);
            int left = row[c - 1];
            int right = (c + (int)vl < cols) ? row[c + (int)vl] : 0;
            vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(v, left, vl);
            vint32m1_t vright = __riscv_vslide1down_vx_i32m1(v, right, vl);

            vint32m1_t vscore = __riscv_vadd_vv_i32m1(v, vleft, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, vright, vl);

            vint32m1_t vup = __riscv_vle32_v_i32m1(up + c, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, vup, vl);
            if (down) {
                vint32m1_t vdown = __riscv_vle32_v_i32m1(down + c, vl);
                vscore = __riscv_vadd_vv_i32m1(vscore, vdown, vl);
            }

            vint32m1_t vupdp = __riscv_vle32_v_i32m1(dp_up + c, vl);
            vint32m1_t A = __riscv_vadd_vv_i32m1(vupdp, vscore, vl);
            vint32m1_t B = vscore;

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t A_shift = __riscv_vslideup_vx_i32m1(vzero, A, off, vl);
                vint32m1_t B_shift = __riscv_vslideup_vx_i32m1(vzero, B, off, vl);

                vint32m1_t A_tmp = __riscv_vadd_vv_i32m1(A_shift, B, vl);
                vint32m1_t A_comb = __riscv_vmax_vv_i32m1(A, A_tmp, vl);
                vint32m1_t B_comb = __riscv_vadd_vv_i32m1(B, B_shift, vl);

                vbool32_t m = __riscv_vmsgeu_vx_u32m1_b32(vid, (unsigned int)off, vl);
                A = __riscv_vmerge_vvm_i32m1(A, A_comb, m, vl);
                B = __riscv_vmerge_vvm_i32m1(B, B_comb, m, vl);
            }

            vint32m1_t vfrom_left = __riscv_vadd_vx_i32m1(B, left_val, vl);
            vint32m1_t vdp = __riscv_vmax_vv_i32m1(vfrom_left, A, vl);
            __riscv_vse32_v_i32m1(dp_row + c, vdp, vl);

            left_val =
                __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vdp, vl - 1, vl));
            c += (int)vl;
        }
    }

    return dp[(rows - 1) * cols + (cols - 1)];
}
