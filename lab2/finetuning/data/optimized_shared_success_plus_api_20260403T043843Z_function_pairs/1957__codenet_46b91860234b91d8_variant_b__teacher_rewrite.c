/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1957
 * Dataset record id: teacher::codenet_46b91860234b91d8_variant_b::grounded_direct_v1
 * sample_id: codenet_46b91860234b91d8_variant_b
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
int build_neighbor_band_map(const int *src, int rows, int cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int i = 0; i < rows; ++i) {
        int row_base = i * cols;
        for (int j = 0; j < cols; ++j) {
            int neighborhood = 0;
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;

            for (int r = r0; r <= r1; ++r) {
                int base = r * cols;
                for (int c = c0; c <= c1; ++c) {
                    neighborhood += src[base + c];
                }
            }

            int fan_sum = 0;
            if (i > 0) {
                int prev_base = (i - 1) * cols;
                int limit = (j < 9) ? j : 9;
                for (int k = 0; k <= limit; ++k) {
                    fan_sum += dst[prev_base + (j - k)];
                }
            }

            dst[row_base + j] = neighborhood + fan_sum;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_neighbor_band_map(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int i = 0; i < rows; ++i) {
        int row_base = i * cols;
        int r0 = (i > 0) ? (i - 1) : i;
        int r1 = (i + 1 < rows) ? (i + 1) : i;

        if (cols <= 2) {
            for (int j = 0; j < cols; ++j) {
                int neighborhood = 0;
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < cols) ? (j + 1) : j;
                for (int r = r0; r <= r1; ++r) {
                    int base = r * cols;
                    for (int c = c0; c <= c1; ++c) {
                        neighborhood += src[base + c];
                    }
                }
                dst[row_base + j] = neighborhood;
            }
        } else {
            {
                int neighborhood = 0;
                int j = 0;
                int c0 = 0;
                int c1 = 1;
                for (int r = r0; r <= r1; ++r) {
                    int base = r * cols;
                    for (int c = c0; c <= c1; ++c) {
                        neighborhood += src[base + c];
                    }
                }
                dst[row_base + j] = neighborhood;
            }

            int j = 1;
            while (j < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));
                vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

                for (int r = r0; r <= r1; ++r) {
                    int base = r * cols;
                    const int32_t *p_left = (const int32_t *)(src + base + j - 1);
                    const int32_t *p_mid = (const int32_t *)(src + base + j);
                    const int32_t *p_right = (const int32_t *)(src + base + j + 1);

                    vint32m1_t v_left = __riscv_vle32_v_i32m1(p_left, vl);
                    vint32m1_t v_mid = __riscv_vle32_v_i32m1(p_mid, vl);
                    vint32m1_t v_right = __riscv_vle32_v_i32m1(p_right, vl);

                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_mid, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(dst + row_base + j), v_sum, vl);
                j += (int)vl;
            }

            {
                int neighborhood = 0;
                int j_last = cols - 1;
                int c0 = j_last - 1;
                int c1 = j_last;
                for (int r = r0; r <= r1; ++r) {
                    int base = r * cols;
                    for (int c = c0; c <= c1; ++c) {
                        neighborhood += src[base + c];
                    }
                }
                dst[row_base + j_last] = neighborhood;
            }
        }

        if (i > 0) {
            int prev_base = (i - 1) * cols;
            const int *prev = dst + prev_base;

            int j = 0;
            int head = cols < 9 ? cols : 9;
            for (; j < head; ++j) {
                int fan_sum = 0;
                for (int k = 0; k <= j; ++k) {
                    fan_sum += prev[j - k];
                }
                dst[row_base + j] += fan_sum;
            }

            while (j < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)(prev + j), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(prev + j - 1), vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(prev + j - 2), vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(prev + j - 3), vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(prev + j - 4), vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(prev + j - 5), vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(prev + j - 6), vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(prev + j - 7), vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(prev + j - 8), vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(prev + j - 9), vl), vl);

                vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)(dst + row_base + j), vl);
                vdst = __riscv_vadd_vv_i32m1(vdst, vsum, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + row_base + j), vdst, vl);
                j += (int)vl;
            }
        }
    }

    return 0;
}
