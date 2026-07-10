/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4144
 * Dataset record id: teacher::codenet_9f02d8da54cbab08_variant_b::grounded_direct_v1
 * sample_id: codenet_9f02d8da54cbab08_variant_b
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
void partition_rows_and_neighbor_sum(const int *src, int *partitioned, int *neighbor_sum, int rows, int cols, int pivot)
{
    int r;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    r = 0;
    while (r < rows) {
        int base = r * cols;
        int c = 0;
        while (c < cols) {
            partitioned[base + c] = src[base + c];
            c++;
        }

        int left = 0;
        int right = cols - 1;
        while (left <= right) {
            while (left <= right && partitioned[base + left] <= pivot) {
                left++;
            }
            while (left <= right && partitioned[base + right] > pivot) {
                right--;
            }
            if (left < right) {
                int t = partitioned[base + left];
                partitioned[base + left] = partitioned[base + right];
                partitioned[base + right] = t;
                left++;
                right--;
            }
        }

        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += partitioned[rr * cols + cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }
            neighbor_sum[r * cols + c] = sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void partition_rows_and_neighbor_sum(const int *src, int *partitioned, int *neighbor_sum, int rows, int cols, int pivot)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int base = r * cols;

        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + base + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(partitioned + base + c), v, vl);
            c += (int)vl;
        }

        int left = 0;
        int right = cols - 1;
        while (left <= right) {
            while (left <= right && partitioned[base + left] <= pivot) {
                left++;
            }
            while (left <= right && partitioned[base + right] > pivot) {
                right--;
            }
            if (left < right) {
                int t = partitioned[base + left];
                partitioned[base + left] = partitioned[base + right];
                partitioned[base + right] = t;
                left++;
                right--;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int base = r * cols;

        if (cols > 2) {
            for (int c = 1; c < cols - 1;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                if (r > 0) {
                    const int *prow = partitioned + (ptrdiff_t)(r - 1) * cols;
                    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(prow + c - 1), vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(prow + c), vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(prow + c + 1), vl);
                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, v2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                }

                {
                    const int *prow = partitioned + (ptrdiff_t)r * cols;
                    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(prow + c - 1), vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(prow + c), vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(prow + c + 1), vl);
                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, v2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                }

                if (r + 1 < rows) {
                    const int *prow = partitioned + (ptrdiff_t)(r + 1) * cols;
                    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(prow + c - 1), vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(prow + c), vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(prow + c + 1), vl);
                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, v2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(neighbor_sum + base + c), vsum, vl);
                c += (int)vl;
            }

            {
                int sum = 0;
                if (r > 0) {
                    const int *prow = partitioned + (ptrdiff_t)(r - 1) * cols;
                    sum += prow[0] + prow[1];
                }
                {
                    const int *prow = partitioned + (ptrdiff_t)r * cols;
                    sum += prow[0] + prow[1];
                }
                if (r + 1 < rows) {
                    const int *prow = partitioned + (ptrdiff_t)(r + 1) * cols;
                    sum += prow[0] + prow[1];
                }
                neighbor_sum[base] = sum;
            }

            {
                const int c_last = cols - 1;
                const int c_prev = c_last - 1;
                int sum = 0;
                if (r > 0) {
                    const int *prow = partitioned + (ptrdiff_t)(r - 1) * cols;
                    sum += prow[c_prev] + prow[c_last];
                }
                {
                    const int *prow = partitioned + (ptrdiff_t)r * cols;
                    sum += prow[c_prev] + prow[c_last];
                }
                if (r + 1 < rows) {
                    const int *prow = partitioned + (ptrdiff_t)(r + 1) * cols;
                    sum += prow[c_prev] + prow[c_last];
                }
                neighbor_sum[base + c_last] = sum;
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += partitioned[rr * cols + cc];
                    }
                }
                neighbor_sum[base + c] = sum;
            }
        }
    }
}
