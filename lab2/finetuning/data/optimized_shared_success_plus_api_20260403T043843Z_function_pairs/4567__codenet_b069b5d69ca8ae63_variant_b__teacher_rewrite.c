/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4567
 * Dataset record id: teacher::codenet_b069b5d69ca8ae63_variant_b::grounded_direct_v1
 * sample_id: codenet_b069b5d69ca8ae63_variant_b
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
int build_neighborhood_gcd_map(const int *src, int rows, int cols, long long *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return -1;
    }

    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int idx = i * cols + j;
            long long center = src[idx];
            if (center < 0) {
                center = -center;
            }

            long long neighbor_sum = 0;
            int r = i - 1;
            while (r <= i + 1) {
                int c = j - 1;
                while (c <= j + 1) {
                    if (r >= 0 && r < rows && c >= 0 && c < cols && (r != i || c != j)) {
                        neighbor_sum += src[r * cols + c];
                    }
                    c++;
                }
                r++;
            }

            if (neighbor_sum < 0) {
                neighbor_sum = -neighbor_sum;
            }

            long long a = center;
            long long b = neighbor_sum;
            while (b != 0) {
                long long rem = a % b;
                a = b;
                b = rem;
            }

            dst[idx] = a;
            j++;
        }
        i++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_neighborhood_gcd_map(const int *src, int rows, int cols, long long *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                size_t idx = (size_t)i * (size_t)cols + (size_t)j;
                int64_t center = (int64_t)src[idx];
                if (center < 0) {
                    center = -center;
                }

                int64_t neighbor_sum = 0;
                for (int r = i - 1; r <= i + 1; ++r) {
                    for (int c = j - 1; c <= j + 1; ++c) {
                        if (r >= 0 && r < rows && c >= 0 && c < cols && (r != i || c != j)) {
                            neighbor_sum += (int64_t)src[(size_t)r * (size_t)cols + (size_t)c];
                        }
                    }
                }

                if (neighbor_sum < 0) {
                    neighbor_sum = -neighbor_sum;
                }

                int64_t a = center;
                int64_t b = neighbor_sum;
                while (b != 0) {
                    int64_t rem = a % b;
                    a = b;
                    b = rem;
                }

                dst[idx] = (long long)a;
            }
        }
        return 0;
    }

    {
        int i = 0;
        for (int j = 0; j < cols; ++j) {
            size_t idx = (size_t)i * (size_t)cols + (size_t)j;
            int64_t center = (int64_t)src[idx];
            if (center < 0) {
                center = -center;
            }

            int64_t neighbor_sum = 0;
            for (int r = i - 1; r <= i + 1; ++r) {
                for (int c = j - 1; c <= j + 1; ++c) {
                    if (r >= 0 && r < rows && c >= 0 && c < cols && (r != i || c != j)) {
                        neighbor_sum += (int64_t)src[(size_t)r * (size_t)cols + (size_t)c];
                    }
                }
            }

            if (neighbor_sum < 0) {
                neighbor_sum = -neighbor_sum;
            }

            int64_t a = center;
            int64_t b = neighbor_sum;
            while (b != 0) {
                int64_t rem = a % b;
                a = b;
                b = rem;
            }

            dst[idx] = (long long)a;
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        {
            int j = 0;
            size_t idx = (size_t)i * (size_t)cols + (size_t)j;
            int64_t center = (int64_t)src[idx];
            if (center < 0) {
                center = -center;
            }

            int64_t neighbor_sum = 0;
            for (int r = i - 1; r <= i + 1; ++r) {
                for (int c = j - 1; c <= j + 1; ++c) {
                    if (r >= 0 && r < rows && c >= 0 && c < cols && (r != i || c != j)) {
                        neighbor_sum += (int64_t)src[(size_t)r * (size_t)cols + (size_t)c];
                    }
                }
            }

            if (neighbor_sum < 0) {
                neighbor_sum = -neighbor_sum;
            }

            int64_t a = center;
            int64_t b = neighbor_sum;
            while (b != 0) {
                int64_t rem = a % b;
                a = b;
                b = rem;
            }

            dst[idx] = (long long)a;
        }

        const int *row_prev = src + (ptrdiff_t)(i - 1) * (ptrdiff_t)cols;
        const int *row_cur = src + (ptrdiff_t)i * (ptrdiff_t)cols;
        const int *row_next = src + (ptrdiff_t)(i + 1) * (ptrdiff_t)cols;
        long long *outrow = dst + (ptrdiff_t)i * (ptrdiff_t)cols;

        for (int j = 1; j < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

            vint32m1_t t0 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (j - 1)), vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + j), vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (j + 1)), vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j - 1)), vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j + 1)), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (j - 1)), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + j), vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (j + 1)), vl);

            vint32m1_t c32 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + j), vl);

            vint64m2_t sum = __riscv_vwadd_vx_i64m2(t0, 0, vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(t1, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(t2, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(m0, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(m2, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(b0, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(b1, 0, vl), vl);
            sum = __riscv_vadd_vv_i64m2(sum, __riscv_vwadd_vx_i64m2(b2, 0, vl), vl);

            vint64m2_t center = __riscv_vwadd_vx_i64m2(c32, 0, vl);

            vint64m2_t z64 = __riscv_vmv_v_x_i64m2(0, vl);
            vint64m2_t center_neg = __riscv_vsub_vv_i64m2(z64, center, vl);
            vint64m2_t center_abs = __riscv_vmax_vv_i64m2(center, center_neg, vl);

            vint64m2_t sum_neg = __riscv_vsub_vv_i64m2(z64, sum, vl);
            vint64m2_t sum_abs = __riscv_vmax_vv_i64m2(sum, sum_neg, vl);

            vint64m2_t a = center_abs;
            vint64m2_t b = sum_abs;
            vbool32_t active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            while (__riscv_vcpop_m_b32(active, vl) != 0) {
                vint64m2_t r = __riscv_vrem_vv_i64m2_m(active, a, b, vl);
                a = __riscv_vmerge_vvm_i64m2(a, b, active, vl);
                b = __riscv_vmerge_vvm_i64m2(b, r, active, vl);
                active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            }

            __riscv_vse64_v_i64m2((int64_t *)(outrow + j), a, vl);
            j += (int)vl;
        }

        {
            int j2 = cols - 1;
            size_t idx = (size_t)i * (size_t)cols + (size_t)j2;
            int64_t center = (int64_t)src[idx];
            if (center < 0) {
                center = -center;
            }

            int64_t neighbor_sum = 0;
            for (int r = i - 1; r <= i + 1; ++r) {
                for (int c = j2 - 1; c <= j2 + 1; ++c) {
                    if (r >= 0 && r < rows && c >= 0 && c < cols && (r != i || c != j2)) {
                        neighbor_sum += (int64_t)src[(size_t)r * (size_t)cols + (size_t)c];
                    }
                }
            }

            if (neighbor_sum < 0) {
                neighbor_sum = -neighbor_sum;
            }

            int64_t a = center;
            int64_t b = neighbor_sum;
            while (b != 0) {
                int64_t rem = a % b;
                a = b;
                b = rem;
            }

            dst[idx] = (long long)a;
        }
    }

    {
        int i = rows - 1;
        for (int j = 0; j < cols; ++j) {
            size_t idx = (size_t)i * (size_t)cols + (size_t)j;
            int64_t center = (int64_t)src[idx];
            if (center < 0) {
                center = -center;
            }

            int64_t neighbor_sum = 0;
            for (int r = i - 1; r <= i + 1; ++r) {
                for (int c = j - 1; c <= j + 1; ++c) {
                    if (r >= 0 && r < rows && c >= 0 && c < cols && (r != i || c != j)) {
                        neighbor_sum += (int64_t)src[(size_t)r * (size_t)cols + (size_t)c];
                    }
                }
            }

            if (neighbor_sum < 0) {
                neighbor_sum = -neighbor_sum;
            }

            int64_t a = center;
            int64_t b = neighbor_sum;
            while (b != 0) {
                int64_t rem = a % b;
                a = b;
                b = rem;
            }

            dst[idx] = (long long)a;
        }
    }

    return 0;
}
