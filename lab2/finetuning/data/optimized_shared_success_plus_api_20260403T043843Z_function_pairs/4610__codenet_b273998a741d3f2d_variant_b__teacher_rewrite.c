/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4610
 * Dataset record id: teacher::codenet_b273998a741d3f2d_variant_b::grounded_direct_v1
 * sample_id: codenet_b273998a741d3f2d_variant_b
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
int partition_and_neighborhood_sum(const int *src, int *workspace, int *dst, int rows, int cols, int pivot)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int split_acc = 0;
    int r = 0;
    while (r < rows) {
        const int *row_src = src + r * cols;
        int *row_work = workspace + r * cols;

        int c = 0;
        while (c < cols) {
            row_work[c] = row_src[c];
            c++;
        }

        int i = -1;
        int j = cols;
        while (1) {
            do {
                i++;
            } while (i < cols && row_work[i] < pivot);

            do {
                j--;
            } while (j >= 0 && row_work[j] >= pivot);

            if (i >= j) {
                break;
            }

            int t = row_work[i];
            row_work[i] = row_work[j];
            row_work[j] = t;
        }

        split_acc += i;
        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int sum = 0;
            int rr = r0;
            while (rr <= r1) {
                int cc = c0;
                while (cc <= c1) {
                    sum += workspace[rr * cols + cc];
                    cc++;
                }
                rr++;
            }

            dst[r * cols + c] = sum;
            c++;
        }
        r++;
    }

    return split_acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_and_neighborhood_sum(const int *src, int *workspace, int *dst, int rows, int cols, int pivot)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int split_acc = 0;
    int r = 0;
    while (r < rows) {
        const int *row_src = src + r * cols;
        int *row_work = workspace + r * cols;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_src + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(row_work + c), v, vl);
            c += (int)vl;
        }

        int i = -1;
        int j = cols;
        while (1) {
            do {
                i++;
            } while (i < cols && row_work[i] < pivot);

            do {
                j--;
            } while (j >= 0 && row_work[j] >= pivot);

            if (i >= j) {
                break;
            }

            int t = row_work[i];
            row_work[i] = row_work[j];
            row_work[j] = t;
        }

        split_acc += i;
        r++;
    }

    r = 0;
    while (r < rows) {
        int *row_dst = dst + r * cols;
        int top = (r == 0);
        int bottom = (r == rows - 1);

        if (cols == 1) {
            int sum = workspace[r * cols];
            if (!top) {
                sum += workspace[(r - 1) * cols];
            }
            if (!bottom) {
                sum += workspace[(r + 1) * cols];
            }
            row_dst[0] = sum;
            r++;
            continue;
        }

        {
            int c = 0;
            int c0 = 0;
            int c1 = 1;
            int sum = 0;
            int r0 = top ? r : (r - 1);
            int r1 = bottom ? r : (r + 1);
            int rr = r0;
            while (rr <= r1) {
                sum += workspace[rr * cols + c0];
                sum += workspace[rr * cols + c1];
                rr++;
            }
            row_dst[c] = sum;
        }

        if (cols > 2) {
            const int *row_0 = workspace + r * cols;
            const int *row_m1 = top ? 0 : (row_0 - cols);
            const int *row_p1 = bottom ? 0 : (row_0 + cols);

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t b_l = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c - 1), vl);
                vint32m1_t b_m = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c), vl);
                vint32m1_t b_r = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c + 1), vl);
                vint32m1_t sum_0 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(b_l, b_m, vl), b_r, vl);

                vint32m1_t out = sum_0;

                if (row_m1) {
                    vint32m1_t a_l = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c - 1), vl);
                    vint32m1_t a_m = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c), vl);
                    vint32m1_t a_r = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c + 1), vl);
                    vint32m1_t sum_m1 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(a_l, a_m, vl), a_r, vl);
                    out = __riscv_vadd_vv_i32m1(out, sum_m1, vl);
                }

                if (row_p1) {
                    vint32m1_t d_l = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c - 1), vl);
                    vint32m1_t d_m = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c), vl);
                    vint32m1_t d_r = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c + 1), vl);
                    vint32m1_t sum_p1 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(d_l, d_m, vl), d_r, vl);
                    out = __riscv_vadd_vv_i32m1(out, sum_p1, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(row_dst + c), out, vl);
                c += (int)vl;
            }
        }

        {
            int c = cols - 1;
            int c0 = cols - 2;
            int c1 = cols - 1;
            int sum = 0;
            int r0 = top ? r : (r - 1);
            int r1 = bottom ? r : (r + 1);
            int rr = r0;
            while (rr <= r1) {
                sum += workspace[rr * cols + c0];
                sum += workspace[rr * cols + c1];
                rr++;
            }
            row_dst[c] = sum;
        }

        r++;
    }

    return split_acc;
}
