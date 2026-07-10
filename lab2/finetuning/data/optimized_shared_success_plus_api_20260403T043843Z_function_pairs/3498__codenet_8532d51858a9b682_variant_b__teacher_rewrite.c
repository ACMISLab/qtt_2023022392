/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3498
 * Dataset record id: teacher::codenet_8532d51858a9b682_variant_b::grounded_direct_v1
 * sample_id: codenet_8532d51858a9b682_variant_b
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
int count_increasing_column_paths_with_sum(const int *matrix, int rows, int cols, int target_sum, int *workspace) {
    if (!matrix || !workspace || rows <= 0 || cols <= 0 || target_sum < 0) {
        return 0;
    }

    if (cols > 0 && target_sum > 2147483646 / cols - 1) {
        return 0;
    }

    int stride = target_sum + 1;
    int layer_size = cols * stride;
    int *dp_prev = workspace;
    int *dp_curr = workspace + layer_size;

    for (int i = 0; i < layer_size; ++i) {
        dp_prev[i] = 0;
        dp_curr[i] = 0;
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[c];
        if (v >= 0 && v <= target_sum) {
            dp_prev[c * stride + v] = 1;
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int i = 0; i < layer_size; ++i) {
            dp_curr[i] = 0;
        }

        for (int prev_col = 0; prev_col < cols; ++prev_col) {
            int prev_base = prev_col * stride;
            for (int s = 0; s <= target_sum; ++s) {
                int ways = dp_prev[prev_base + s];
                if (ways == 0) {
                    continue;
                }

                for (int col = prev_col + 1; col < cols; ++col) {
                    int v = matrix[r * cols + col];
                    int ns = s + v;
                    if (v >= 0 && ns <= target_sum) {
                        dp_curr[col * stride + ns] += ways;
                    }
                }
            }
        }

        for (int i = 0; i < layer_size; ++i) {
            dp_prev[i] = dp_curr[i];
        }
    }

    int ret = 0;
    for (int c = 0; c < cols; ++c) {
        ret += dp_prev[c * stride + target_sum];
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_column_paths_with_sum(const int *matrix, int rows, int cols, int target_sum, int *workspace)
{
    if (!matrix || !workspace || rows <= 0 || cols <= 0 || target_sum < 0) {
        return 0;
    }

    if (cols > 0 && target_sum > 2147483646 / cols - 1) {
        return 0;
    }

    int stride = target_sum + 1;
    int layer_size = cols * stride;
    int *dp_prev = workspace;
    int *dp_curr = workspace + layer_size;

    {
        int i = 0;
        while (i < layer_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(layer_size - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dp_prev + i, vz, vl);
            __riscv_vse32_v_i32m1(dp_curr + i, vz, vl);
            i += (int)vl;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[c];
        if (v >= 0 && v <= target_sum) {
            dp_prev[c * stride + v] = 1;
        }
    }

    for (int r = 1; r < rows; ++r) {
        int i = 0;
        while (i < layer_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(layer_size - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dp_curr + i, vz, vl);
            i += (int)vl;
        }

        const int *row_ptr = matrix + r * cols;
        for (int prev_col = 0; prev_col < cols; ++prev_col) {
            int prev_base = prev_col * stride;
            const int *src_base = dp_prev + prev_base;

            for (int col = prev_col + 1; col < cols; ++col) {
                int v = row_ptr[col];
                if (v < 0 || v > target_sum) {
                    continue;
                }

                int limit = target_sum - v;
                int *dst = dp_curr + col * stride + v;
                int s = 0;
                while (s <= limit) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(limit + 1 - s));
                    vint32m1_t vdst = __riscv_vle32_v_i32m1(dst + s, vl);
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(src_base + s, vl);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                    __riscv_vse32_v_i32m1(dst + s, vsum, vl);
                    s += (int)vl;
                }
            }
        }

        i = 0;
        while (i < layer_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(layer_size - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(dp_curr + i, vl);
            __riscv_vse32_v_i32m1(dp_prev + i, v, vl);
            i += (int)vl;
        }
    }

    int ret = 0;
    {
        const int *base = dp_prev + target_sum;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t remaining = (size_t)cols;
        size_t vlmax = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t c = 0;
        while (c < remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining - c);
            const int32_t *p = (const int32_t *)(base + (ptrdiff_t)c * (ptrdiff_t)stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            c += vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        __riscv_vse32_v_i32m1(&ret, vred, 1);
    }

    return ret;
}
