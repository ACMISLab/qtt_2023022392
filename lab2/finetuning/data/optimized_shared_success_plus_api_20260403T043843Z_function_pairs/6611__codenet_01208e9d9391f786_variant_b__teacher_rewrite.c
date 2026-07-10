/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6611
 * Dataset record id: teacher::codenet_01208e9d9391f786_variant_b::grounded_direct_v1
 * sample_id: codenet_01208e9d9391f786_variant_b
 * split: val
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
int zero_sparse_stencil3x3(const int *src, int rows, int cols, int *dst) {
    int r = 0;
    int processed = 0;

    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    while (r < rows) {
        int c = 0;

        while (c < cols) {
            while (c < cols && src[r * cols + c] == 0) {
                dst[r * cols + c] = 0;
                c++;
            }

            if (c >= cols) {
                break;
            }

            {
                int run_start = c;
                int j;
                while (c < cols && src[r * cols + c] != 0) {
                    c++;
                }

                j = run_start;
                while (j < c) {
                    int sum = 0;
                    int rr = r - 1;

                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = j - 1;
                            while (cc <= j + 1) {
                                if (cc >= 0 && cc < cols) {
                                    sum += src[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    dst[r * cols + j] = sum;
                    processed++;
                    j++;
                }
            }
        }

        r++;
    }

    return processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int zero_sparse_stencil3x3(const int *src, int rows, int cols, int *dst)
{
    int processed = 0;

    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = src + r * cols;
        int *dst_row = dst + r * cols;

        if (r > 0 && r + 1 < rows && cols > 2) {
            // Boundaries (c==0 and c==cols-1) scalar.
            for (int c = 0; c < cols; c += (cols - 1)) {
                int v = src_row[c];
                if (v == 0) {
                    dst_row[c] = 0;
                } else {
                    int sum = 0;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        const int *srow = src + rr * cols;
                        int c0 = c - 1;
                        if (c0 < 0) c0 = 0;
                        int c1 = c + 1;
                        if (c1 >= cols) c1 = cols - 1;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += srow[cc];
                        }
                    }
                    dst_row[c] = sum;
                    processed++;
                }
            }

            const int *top = src + (r - 1) * cols;
            const int *mid = src + r * cols;
            const int *bot = src + (r + 1) * cols;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
            vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int c = 1; c < cols - 1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t top_l = __riscv_vle32_v_i32m1(top + c - 1, vl);
                vint32m1_t top_m = __riscv_vle32_v_i32m1(top + c, vl);
                vint32m1_t top_r = __riscv_vle32_v_i32m1(top + c + 1, vl);
                vint32m1_t mid_l = __riscv_vle32_v_i32m1(mid + c - 1, vl);
                vint32m1_t mid_m = __riscv_vle32_v_i32m1(mid + c, vl);
                vint32m1_t mid_r = __riscv_vle32_v_i32m1(mid + c + 1, vl);
                vint32m1_t bot_l = __riscv_vle32_v_i32m1(bot + c - 1, vl);
                vint32m1_t bot_m = __riscv_vle32_v_i32m1(bot + c, vl);
                vint32m1_t bot_r = __riscv_vle32_v_i32m1(bot + c + 1, vl);

                vint32m1_t sum0 = __riscv_vadd_vv_i32m1(top_l, top_m, vl);
                vint32m1_t sum1 = __riscv_vadd_vv_i32m1(sum0, top_r, vl);
                vint32m1_t sum2 = __riscv_vadd_vv_i32m1(sum1, mid_l, vl);
                vint32m1_t sum3 = __riscv_vadd_vv_i32m1(sum2, mid_m, vl);
                vint32m1_t sum4 = __riscv_vadd_vv_i32m1(sum3, mid_r, vl);
                vint32m1_t sum5 = __riscv_vadd_vv_i32m1(sum4, bot_l, vl);
                vint32m1_t sum6 = __riscv_vadd_vv_i32m1(sum5, bot_m, vl);
                vint32m1_t sum7 = __riscv_vadd_vv_i32m1(sum6, bot_r, vl);

                vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(mid_m, 0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, sum7, mnz, vl);
                __riscv_vse32_v_i32m1(dst_row + c, vout, vl);

                vcount = __riscv_vadd_vx_i32m1_m(mnz, vcount, 1, vl);
                c += (int)vl;
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero_max, vlmax);
            processed += __riscv_vmv_x_s_i32m1_i32(vred);
        } else {
            // Boundary rows or too-narrow columns: scalar fallback.
            for (int c = 0; c < cols; ++c) {
                int v = src_row[c];
                if (v == 0) {
                    dst_row[c] = 0;
                    continue;
                }
                int sum = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if ((unsigned)rr >= (unsigned)rows) continue;
                    const int *srow = src + rr * cols;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if ((unsigned)cc >= (unsigned)cols) continue;
                        sum += srow[cc];
                    }
                }
                dst_row[c] = sum;
                processed++;
            }
        }
    }

    return processed;
}
