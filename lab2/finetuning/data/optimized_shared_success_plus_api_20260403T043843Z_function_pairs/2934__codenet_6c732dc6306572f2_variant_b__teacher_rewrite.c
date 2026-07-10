/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2934
 * Dataset record id: teacher::codenet_6c732dc6306572f2_variant_b::grounded_direct_v1
 * sample_id: codenet_6c732dc6306572f2_variant_b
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
void compute_future_block_gap(const int *src, int rows, int cols, int block_h, int block_w, long long *gap) {
    int r, c;

    if (!src || !gap || rows <= 0 || cols <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            gap[r * cols + c] = 0;
        }
    }

    if (block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) {
        return;
    }

    int valid_rows = rows - block_h + 1;
    int valid_cols = cols - block_w + 1;

    long long col_acc[cols];
    for (c = 0; c < cols; ++c) {
        col_acc[c] = 0;
    }

    long long block_sum[valid_rows][valid_cols];

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            col_acc[c] += src[r * cols + c];
            if (r >= block_h) {
                col_acc[c] -= src[(r - block_h) * cols + c];
            }
        }

        if (r >= block_h - 1) {
            int top = r - block_h + 1;
            long long run = 0;

            for (c = 0; c < cols; ++c) {
                run += col_acc[c];
                if (c >= block_w) {
                    run -= col_acc[c - block_w];
                }
                if (c >= block_w - 1) {
                    int left = c - block_w + 1;
                    block_sum[top][left] = run;
                }
            }
        }
    }

    for (r = valid_rows - 1; r >= 0; --r) {
        for (c = valid_cols - 1; c >= 0; --c) {
            long long best = block_sum[r][c];

            if (r + 1 < valid_rows) {
                long long v = gap[(r + 1) * cols + c];
                if (v > best) {
                    best = v;
                }
            }
            if (c + 1 < valid_cols) {
                long long v = gap[r * cols + (c + 1)];
                if (v > best) {
                    best = v;
                }
            }
            if (r + 1 < valid_rows && c + 1 < valid_cols) {
                long long v = gap[(r + 1) * cols + (c + 1)];
                if (v > best) {
                    best = v;
                }
            }

            gap[r * cols + c] = best;
        }
    }

    for (r = 0; r < valid_rows; ++r) {
        for (c = 0; c < valid_cols; ++c) {
            gap[r * cols + c] -= block_sum[r][c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_future_block_gap(const int *src, int rows, int cols, int block_h, int block_w, long long *gap)
{
    int r, c;

    if (!src || !gap || rows <= 0 || cols <= 0) {
        return;
    }

    {
        size_t total = (size_t)rows * (size_t)cols;
        size_t i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e64m1(total - i);
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(gap + i), vzero, vl);
            i += vl;
        }
    }

    if (block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) {
        return;
    }

    int valid_rows = rows - block_h + 1;
    int valid_cols = cols - block_w + 1;

    long long col_acc[cols];
    {
        int i = 0;
        while (i < cols) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(cols - i));
            vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
            __riscv_vse64_v_i64m2((int64_t *)(col_acc + i), vzero, vl);
            i += (int)vl;
        }
    }

    long long block_sum[(size_t)valid_rows * (size_t)valid_cols];

    for (r = 0; r < rows; ++r) {
        const int *rowp = src + (size_t)r * (size_t)cols;
        const int *rowm = (r >= block_h) ? (src + (size_t)(r - block_h) * (size_t)cols) : (const int *)0;

        size_t cc = 0;
        while (cc < (size_t)cols) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)cols - cc);
            vint64m2_t vacc = __riscv_vle64_v_i64m2((const int64_t *)(col_acc + cc), vl);

            vint32m1_t vcur32 = __riscv_vle32_v_i32m1((const int32_t *)(rowp + cc), vl);
            vint64m2_t vcur64 = __riscv_vwcvt_x_x_v_i64m2(vcur32, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vcur64, vl);

            if (rowm) {
                vint32m1_t vold32 = __riscv_vle32_v_i32m1((const int32_t *)(rowm + cc), vl);
                vint64m2_t vold64 = __riscv_vwcvt_x_x_v_i64m2(vold32, vl);
                vacc = __riscv_vsub_vv_i64m2(vacc, vold64, vl);
            }

            __riscv_vse64_v_i64m2((int64_t *)(col_acc + cc), vacc, vl);
            cc += vl;
        }

        if (r >= block_h - 1) {
            int top = r - block_h + 1;
            long long run = 0;
            for (c = 0; c < cols; ++c) {
                run += col_acc[c];
                if (c >= block_w) {
                    run -= col_acc[c - block_w];
                }
                if (c >= block_w - 1) {
                    int left = c - block_w + 1;
                    block_sum[(size_t)top * (size_t)valid_cols + (size_t)left] = run;
                }
            }
        }
    }

    for (r = valid_rows - 1; r >= 0; --r) {
        for (c = valid_cols - 1; c >= 0; --c) {
            long long best = block_sum[(size_t)r * (size_t)valid_cols + (size_t)c];

            if (r + 1 < valid_rows) {
                long long v = gap[(r + 1) * cols + c];
                if (v > best) {
                    best = v;
                }
            }
            if (c + 1 < valid_cols) {
                long long v = gap[r * cols + (c + 1)];
                if (v > best) {
                    best = v;
                }
            }
            if (r + 1 < valid_rows && c + 1 < valid_cols) {
                long long v = gap[(r + 1) * cols + (c + 1)];
                if (v > best) {
                    best = v;
                }
            }

            gap[r * cols + c] = best;
        }
    }

    for (r = 0; r < valid_rows; ++r) {
        c = 0;
        while (c < valid_cols) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(valid_cols - c));
            int64_t *gp = (int64_t *)(gap + (size_t)r * (size_t)cols + (size_t)c);
            const int64_t *bp = (const int64_t *)(block_sum + (size_t)r * (size_t)valid_cols + (size_t)c);
            vint64m2_t vg = __riscv_vle64_v_i64m2(gp, vl);
            vint64m2_t vb = __riscv_vle64_v_i64m2(bp, vl);
            vg = __riscv_vsub_vv_i64m2(vg, vb, vl);
            __riscv_vse64_v_i64m2(gp, vg, vl);
            c += (int)vl;
        }
    }
}
