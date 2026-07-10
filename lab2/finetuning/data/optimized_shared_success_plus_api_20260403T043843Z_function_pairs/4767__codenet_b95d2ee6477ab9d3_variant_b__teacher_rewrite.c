/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4767
 * Dataset record id: teacher::codenet_b95d2ee6477ab9d3_variant_b::grounded_direct_v1
 * sample_id: codenet_b95d2ee6477ab9d3_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void matrix_relax_and_neighborhood_average(const int *src, int *work, int *dst, int rows, int cols, int passes) {
    int i, j, p;

    if (!src || !work || !dst || rows <= 0 || cols <= 0 || passes < 0) {
        return;
    }

    for (i = 0; i < rows * cols; ++i) {
        work[i] = src[i];
    }

    for (p = 0; p < passes; ++p) {
        for (i = 0; i < rows; ++i) {
            int base = i * cols;
            if ((p & 1) == 0) {
                for (j = cols - 1; j > 0; --j) {
                    int left = base + j - 1;
                    int right = base + j;
                    if (work[left] > work[right]) {
                        int t = work[left];
                        work[left] = work[right];
                        work[right] = t;
                    }
                }
            } else {
                for (j = 0; j + 1 < cols; ++j) {
                    int left = base + j;
                    int right = base + j + 1;
                    if (work[left] > work[right]) {
                        int t = work[left];
                        work[left] = work[right];
                        work[right] = t;
                    }
                }
            }
        }
    }

    for (i = 0; i < rows; ++i) {
        for (j = 0; j < cols; ++j) {
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;
            int r, c;
            int sum = 0;
            int count = 0;

            for (r = r0; r <= r1; ++r) {
                int row_off = r * cols;
                for (c = c0; c <= c1; ++c) {
                    sum += work[row_off + c];
                    ++count;
                }
            }

            dst[j * rows + i] = sum / count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_relax_and_neighborhood_average(const int *src, int *work, int *dst, int rows, int cols, int passes)
{
    int i, j, p;

    if (!src || !work || !dst || rows <= 0 || cols <= 0 || passes < 0) {
        return;
    }

    {
        int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + idx), vl);
            __riscv_vse32_v_i32m1((int32_t *)(work + idx), v, vl);
            idx += (int)vl;
        }
    }

    for (p = 0; p < passes; ++p) {
        for (i = 0; i < rows; ++i) {
            int base = i * cols;
            if ((p & 1) == 0) {
                for (j = cols - 1; j > 0; --j) {
                    int left = base + j - 1;
                    int right = base + j;
                    if (work[left] > work[right]) {
                        int t = work[left];
                        work[left] = work[right];
                        work[right] = t;
                    }
                }
            } else {
                for (j = 0; j + 1 < cols; ++j) {
                    int left = base + j;
                    int right = base + j + 1;
                    if (work[left] > work[right]) {
                        int t = work[left];
                        work[left] = work[right];
                        work[right] = t;
                    }
                }
            }
        }
    }

    if (rows <= 2 || cols <= 2) {
        for (i = 0; i < rows; ++i) {
            for (j = 0; j < cols; ++j) {
                int r0 = (i > 0) ? (i - 1) : i;
                int r1 = (i + 1 < rows) ? (i + 1) : i;
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < cols) ? (j + 1) : j;
                int sum = 0;
                int count = 0;
                for (int r = r0; r <= r1; ++r) {
                    int row_off = r * cols;
                    for (int c = c0; c <= c1; ++c) {
                        sum += work[row_off + c];
                        ++count;
                    }
                }
                dst[j * rows + i] = sum / count;
            }
        }
        return;
    }

    int last_row = rows - 1;
    int last_col = cols - 1;

    i = 0;
    for (j = 0; j < cols; ++j) {
        int c0 = (j > 0) ? (j - 1) : j;
        int c1 = (j + 1 < cols) ? (j + 1) : j;
        int sum = 0;
        int count = 0;
        for (int r = 0; r <= 1; ++r) {
            int row_off = r * cols;
            for (int c = c0; c <= c1; ++c) {
                sum += work[row_off + c];
                ++count;
            }
        }
        dst[j * rows] = sum / count;
    }

    i = last_row;
    for (j = 0; j < cols; ++j) {
        int c0 = (j > 0) ? (j - 1) : j;
        int c1 = (j + 1 < cols) ? (j + 1) : j;
        int sum = 0;
        int count = 0;
        for (int r = last_row - 1; r <= last_row; ++r) {
            int row_off = r * cols;
            for (int c = c0; c <= c1; ++c) {
                sum += work[row_off + c];
                ++count;
            }
        }
        dst[j * rows + last_row] = sum / count;
    }

    for (i = 1; i < last_row; ++i) {
        int sum = 0;
        int count = 0;
        for (int r = i - 1; r <= i + 1; ++r) {
            int row_off = r * cols;
            for (int c = 0; c <= 1; ++c) {
                sum += work[row_off + c];
                ++count;
            }
        }
        dst[i] = sum / count;

        sum = 0;
        count = 0;
        for (int r = i - 1; r <= i + 1; ++r) {
            int row_off = r * cols;
            for (int c = last_col - 1; c <= last_col; ++c) {
                sum += work[row_off + c];
                ++count;
            }
        }
        dst[last_col * rows + i] = sum / count;
    }

    ptrdiff_t out_stride = (ptrdiff_t)rows * (ptrdiff_t)sizeof(int);
    const uint32_t div9_magic = 0x38E38E39u;

    for (i = 1; i < last_row; ++i) {
        int j0 = 1;
        while (j0 < last_col) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(last_col - j0));
            const int32_t *r0 = (const int32_t *)(work + (i - 1) * cols + j0);
            const int32_t *r1 = (const int32_t *)(work + i * cols + j0);
            const int32_t *r2 = (const int32_t *)(work + (i + 1) * cols + j0);

            vint32m1_t v = __riscv_vle32_v_i32m1(r0 - 1, vl);
            v = __riscv_vadd_vv_i32m1(v, __riscv_vle32_v_i32m1(r0, vl), vl);
            v = __riscv_vadd_vv_i32m1(v, __riscv_vle32_v_i32m1(r0 + 1, vl), vl);

            v = __riscv_vadd_vv_i32m1(v, __riscv_vle32_v_i32m1(r1 - 1, vl), vl);
            v = __riscv_vadd_vv_i32m1(v, __riscv_vle32_v_i32m1(r1, vl), vl);
            v = __riscv_vadd_vv_i32m1(v, __riscv_vle32_v_i32m1(r1 + 1, vl), vl);

            v = __riscv_vadd_vv_i32m1(v, __riscv_vle32_v_i32m1(r2 - 1, vl), vl);
            v = __riscv_vadd_vv_i32m1(v, __riscv_vle32_v_i32m1(r2, vl), vl);
            v = __riscv_vadd_vv_i32m1(v, __riscv_vle32_v_i32m1(r2 + 1, vl), vl);

            vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
            vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v);
            vuint32m1_t signu = __riscv_vreinterpret_v_i32m1_u32m1(sign);
            vuint32m1_t absu = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vu, signu, vl), signu, vl);
            vuint32m1_t q = __riscv_vmulhu_vx_u32m1(absu, div9_magic, vl);
            q = __riscv_vsrl_vx_u32m1(q, 1, vl);

            vint32m1_t qi = __riscv_vreinterpret_v_u32m1_i32m1(q);
            qi = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(qi, sign, vl), sign, vl);

            __riscv_vsse32_v_i32m1((int32_t *)(dst + (ptrdiff_t)j0 * rows + i), out_stride, qi, vl);
            j0 += (int)vl;
        }
    }
}
