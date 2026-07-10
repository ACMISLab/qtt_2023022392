/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2153
 * Dataset record id: teacher::codenet_4e1334baf839f6ce_variant_b::grounded_direct_v1
 * sample_id: codenet_4e1334baf839f6ce_variant_b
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
void matrix_neighborhood_rank(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr * cols + cc];
                    ++count;
                }
            }
            dst[r * cols + c] = sum / count;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < cols - 1; ++i) {
            for (int j = 0; j < cols - 1 - i; ++j) {
                int left = r * cols + j;
                int right = left + 1;
                if (dst[left] < dst[right]) {
                    int tmp = dst[right];
                    dst[right] = dst[left];
                    dst[left] = tmp;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_neighborhood_rank(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        if (cols > 2) {
            int row_neighbors = 1 + (r > 0 ? 1 : 0) + (r + 1 < rows ? 1 : 0);
            int divisor = row_neighbors * 3;

            for (int c = 1; c < cols - 1;) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)((cols - 1) - c));
                vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);

                if (r > 0) {
                    const int *top = src + (r - 1) * cols + (c - 1);
                    vint32m1_t t0 = __riscv_vle32_v_i32m1((const int32_t *)(top), vl);
                    vint32m1_t t1 = __riscv_vle32_v_i32m1((const int32_t *)(top + 1), vl);
                    vint32m1_t t2 = __riscv_vle32_v_i32m1((const int32_t *)(top + 2), vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, t0, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, t1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, t2, vl);
                }

                {
                    const int *mid = src + r * cols + (c - 1);
                    vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(mid), vl);
                    vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(mid + 1), vl);
                    vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(mid + 2), vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, m0, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, m1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, m2, vl);
                }

                if (r + 1 < rows) {
                    const int *bot = src + (r + 1) * cols + (c - 1);
                    vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(bot), vl);
                    vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(bot + 1), vl);
                    vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(bot + 2), vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, b0, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, b1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, b2, vl);
                }

                vint32m1_t avgv = __riscv_vdiv_vx_i32m1(sumv, divisor, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + row_base + c), avgv, vl);

                c += (int)vl;
            }
        }

        {
            int c = 0;
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr * cols + cc];
                    ++count;
                }
            }
            dst[row_base + c] = sum / count;
        }

        if (cols > 1) {
            int c = cols - 1;
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr * cols + cc];
                    ++count;
                }
            }
            dst[row_base + c] = sum / count;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < cols - 1; ++i) {
            for (int j = 0; j < cols - 1 - i; ++j) {
                int left = r * cols + j;
                int right = left + 1;
                if (dst[left] < dst[right]) {
                    int tmp = dst[right];
                    dst[right] = dst[left];
                    dst[left] = tmp;
                }
            }
        }
    }
}
