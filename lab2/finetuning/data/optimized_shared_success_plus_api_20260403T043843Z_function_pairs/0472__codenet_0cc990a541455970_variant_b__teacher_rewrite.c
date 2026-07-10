/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0472
 * Dataset record id: teacher::codenet_0cc990a541455970_variant_b::grounded_direct_v1
 * sample_id: codenet_0cc990a541455970_variant_b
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
int matrix_sieve_neighbor_sum(const int *src, int rows, int cols, int *mask, int *dst) {
    int r, c, k;
    int active = 0;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            mask[r * cols + c] = 1;
        }
    }

    if (rows > 0 && cols > 0) {
        mask[0] = 0;
    }
    if (rows > 0 && cols > 1) {
        mask[1] = 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 2; c < cols; ++c) {
            int idx = r * cols + c;
            if (mask[idx] && src[idx] > 0) {
                for (k = 2; c * k < cols; ++k) {
                    mask[r * cols + c * k] = 0;
                }
            }
        }
    }

    for (c = 0; c < cols; ++c) {
        for (r = 2; r < rows; ++r) {
            int idx = r * cols + c;
            if (mask[idx] && src[idx] > 0) {
                for (k = 2; r * k < rows; ++k) {
                    mask[r * k * cols + c] = 0;
                }
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int sum = 0;

            if (!mask[idx]) {
                dst[idx] = 0;
                continue;
            }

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
                    if (mask[rr * cols + cc]) {
                        sum += src[rr * cols + cc];
                    }
                }
            }

            dst[idx] = sum;
            ++active;
        }
    }

    return active;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_sieve_neighbor_sum(const int *src, int rows, int cols, int *mask, int *dst)
{
    int r, c, k;
    int active = 0;

    if (rows > 0 && cols > 0) {
        for (r = 0; r < rows; ++r) {
            int base = r * cols;
            int cc = 0;
            while (cc < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - cc));
                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vse32_v_i32m1(mask + base + cc, ones, vl);
                cc += (int)vl;
            }
        }
    }

    if (rows > 0 && cols > 0) {
        mask[0] = 0;
    }
    if (rows > 0 && cols > 1) {
        mask[1] = 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 2; c < cols; ++c) {
            int idx = r * cols + c;
            if (mask[idx] && src[idx] > 0) {
                for (k = 2; c * k < cols; ++k) {
                    mask[r * cols + c * k] = 0;
                }
            }
        }
    }

    for (c = 0; c < cols; ++c) {
        for (r = 2; r < rows; ++r) {
            int idx = r * cols + c;
            if (mask[idx] && src[idx] > 0) {
                for (k = 2; r * k < rows; ++k) {
                    mask[r * k * cols + c] = 0;
                }
            }
        }
    }

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                int idx = r * cols + c;
                int sum = 0;

                if (!mask[idx]) {
                    dst[idx] = 0;
                    continue;
                }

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
                        if (mask[rr * cols + cc]) {
                            sum += src[rr * cols + cc];
                        }
                    }
                }

                dst[idx] = sum;
                ++active;
            }
        }
    } else {
        /* Top row (scalar). */
        r = 0;
        for (c = 0; c < cols; ++c) {
            int idx = c;
            int sum = 0;
            if (!mask[idx]) {
                dst[idx] = 0;
                continue;
            }
            for (int dr = 0; dr <= 1; ++dr) {
                int rr = r + dr;
                int row_base = rr * cols;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                for (int cc = c0; cc <= c1; ++cc) {
                    int nidx = row_base + cc;
                    if (mask[nidx]) {
                        sum += src[nidx];
                    }
                }
            }
            dst[idx] = sum;
            ++active;
        }

        for (r = 1; r < rows - 1; ++r) {
            const int *src_r0 = src + (r - 1) * cols;
            const int *src_r1 = src + r * cols;
            const int *src_r2 = src + (r + 1) * cols;

            const int *mask_r0 = mask + (r - 1) * cols;
            const int *mask_r1 = mask + r * cols;
            const int *mask_r2 = mask + (r + 1) * cols;

            int *dst_r = dst + r * cols;

            /* Left edge (scalar). */
            c = 0;
            {
                int idx = r * cols;
                int sum = 0;
                if (!mask_r1[0]) {
                    dst_r[0] = 0;
                } else {
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        int row_base = rr * cols;
                        for (int dc = 0; dc <= 1; ++dc) {
                            int nidx = row_base + dc;
                            if (mask[nidx]) {
                                sum += src[nidx];
                            }
                        }
                    }
                    dst_r[0] = sum;
                    ++active;
                }
            }

            /* Interior columns (vector). */
            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t m_center = __riscv_vle32_v_i32m1((const int32_t *)(mask_r1 + c), vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vcnt = __riscv_vredsum_vs_i32m1_i32m1(m_center, vzero, vl);
                active += __riscv_vmv_x_s_i32m1_i32(vcnt);

                vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);

                vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(mask_r0 + c - 1), vl);
                vint32m1_t s0 = __riscv_vle32_v_i32m1((const int32_t *)(src_r0 + c - 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(s0, m0, vl), vl);

                vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(mask_r0 + c), vl);
                vint32m1_t s1 = __riscv_vle32_v_i32m1((const int32_t *)(src_r0 + c), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(s1, m1, vl), vl);

                vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(mask_r0 + c + 1), vl);
                vint32m1_t s2 = __riscv_vle32_v_i32m1((const int32_t *)(src_r0 + c + 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(s2, m2, vl), vl);

                vint32m1_t m3 = __riscv_vle32_v_i32m1((const int32_t *)(mask_r1 + c - 1), vl);
                vint32m1_t s3 = __riscv_vle32_v_i32m1((const int32_t *)(src_r1 + c - 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(s3, m3, vl), vl);

                vint32m1_t s4 = __riscv_vle32_v_i32m1((const int32_t *)(src_r1 + c), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(s4, m_center, vl), vl);

                vint32m1_t m5 = __riscv_vle32_v_i32m1((const int32_t *)(mask_r1 + c + 1), vl);
                vint32m1_t s5 = __riscv_vle32_v_i32m1((const int32_t *)(src_r1 + c + 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(s5, m5, vl), vl);

                vint32m1_t m6 = __riscv_vle32_v_i32m1((const int32_t *)(mask_r2 + c - 1), vl);
                vint32m1_t s6 = __riscv_vle32_v_i32m1((const int32_t *)(src_r2 + c - 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(s6, m6, vl), vl);

                vint32m1_t m7 = __riscv_vle32_v_i32m1((const int32_t *)(mask_r2 + c), vl);
                vint32m1_t s7 = __riscv_vle32_v_i32m1((const int32_t *)(src_r2 + c), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(s7, m7, vl), vl);

                vint32m1_t m8 = __riscv_vle32_v_i32m1((const int32_t *)(mask_r2 + c + 1), vl);
                vint32m1_t s8 = __riscv_vle32_v_i32m1((const int32_t *)(src_r2 + c + 1), vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, __riscv_vmul_vv_i32m1(s8, m8, vl), vl);

                sumv = __riscv_vmul_vv_i32m1(sumv, m_center, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst_r + c), sumv, vl);

                c += (int)vl;
            }

            /* Right edge (scalar). */
            c = cols - 1;
            {
                int sum = 0;
                if (!mask_r1[c]) {
                    dst_r[c] = 0;
                } else {
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        int row_base = rr * cols;
                        for (int dc = -1; dc <= 0; ++dc) {
                            int cc = c + dc;
                            int nidx = row_base + cc;
                            if (mask[nidx]) {
                                sum += src[nidx];
                            }
                        }
                    }
                    dst_r[c] = sum;
                    ++active;
                }
            }
        }

        /* Bottom row (scalar). */
        r = rows - 1;
        for (c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int sum = 0;
            if (!mask[idx]) {
                dst[idx] = 0;
                continue;
            }
            for (int dr = -1; dr <= 0; ++dr) {
                int rr = r + dr;
                int row_base = rr * cols;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                for (int cc = c0; cc <= c1; ++cc) {
                    int nidx = row_base + cc;
                    if (mask[nidx]) {
                        sum += src[nidx];
                    }
                }
            }
            dst[idx] = sum;
            ++active;
        }
    }

    return active;
}
