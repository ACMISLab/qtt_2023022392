/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6177
 * Dataset record id: teacher::codenet_9ef15347ccd9361a_variant_b::whitelist_strict_v1
 * sample_id: codenet_9ef15347ccd9361a_variant_b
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
int build_prime_neighborhood_map(const int *src, int rows, int cols, int src_stride,
                                 int max_value, unsigned char *is_composite,
                                 int *dst, int dst_stride) {
    int i, j, k;

    if (!src || !is_composite || !dst) return 0;
    if (rows <= 0 || cols <= 0) return 0;
    if (src_stride < cols || dst_stride < cols) return 0;
    if (max_value < 2) return 0;

    for (i = 0; i <= max_value; ++i) is_composite[i] = 0;
    is_composite[0] = 1;
    is_composite[1] = 1;

    for (i = 4; i <= max_value; i += 2) is_composite[i] = 1;

    k = 1;
    while ((k + 1) <= max_value / (k + 1)) ++k;

    for (i = 3; i <= k; i += 2) {
        if (!is_composite[i]) {
            int step = i << 1;
            for (j = i * i; j <= max_value; j += step) is_composite[j] = 1;
        }
    }

    {
        int prime_centers = 0;

        for (i = 0; i < rows; ++i) {
            const int *row_ptr = src + i * src_stride;
            int *out_ptr = dst + i * dst_stride;
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;

            for (j = 0; j < cols; ++j) {
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < cols) ? (j + 1) : j;
                int r, c;
                int sum = 0;
                int center = row_ptr[j];
                unsigned int center_idx = (center >= 0)
                                              ? (unsigned int)center
                                              : (unsigned int)(-(center + 1)) + 1u;

                if (center_idx > (unsigned int)max_value) {
                    center_idx %= (unsigned int)(max_value + 1);
                }
                if (center_idx >= 2u && !is_composite[center_idx]) {
                    ++prime_centers;
                }

                for (r = r0; r <= r1; ++r) {
                    const int *nbr_row = src + r * src_stride;
                    for (c = c0; c <= c1; ++c) {
                        int v = nbr_row[c];
                        unsigned int idx = (v >= 0)
                                               ? (unsigned int)v
                                               : (unsigned int)(-(v + 1)) + 1u;

                        if (idx > (unsigned int)max_value) {
                            idx %= (unsigned int)(max_value + 1);
                        }
                        if (idx >= 2u && !is_composite[idx]) {
                            sum += v;
                        }
                    }
                }

                out_ptr[j] = sum;
            }
        }

        return prime_centers;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_neighborhood_map(const int *src, int rows, int cols, int src_stride,
                                 int max_value, unsigned char *is_composite,
                                 int *dst, int dst_stride) {
    int i, j, k;

    if (!src || !is_composite || !dst) return 0;
    if (rows <= 0 || cols <= 0) return 0;
    if (src_stride < cols || dst_stride < cols) return 0;
    if (max_value < 2) return 0;

    {
        size_t n = (size_t)max_value + 1u;
        size_t off = 0;
        while (off < n) {
            size_t vl = __riscv_vsetvl_e8m8(n - off);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
            __riscv_vse8_v_u8m8((uint8_t *)is_composite + off, vz, vl);
            off += vl;
        }
    }
    is_composite[0] = 1;
    is_composite[1] = 1;

    if (max_value >= 4) {
        const int start = 4;
        size_t count = (size_t)((max_value - start) / 2 + 1);
        size_t done = 0;
        while (done < count) {
            size_t vl = __riscv_vsetvl_e8m8(count - done);
            vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
            __riscv_vsse8_v_u8m8((uint8_t *)is_composite + (size_t)start + done * 2u, (ptrdiff_t)2,
                                 vone, vl);
            done += vl;
        }
    }

    k = 1;
    while ((k + 1) <= max_value / (k + 1)) ++k;

    for (i = 3; i <= k; i += 2) {
        if (!is_composite[i]) {
            int step = i << 1;
            int jj = i * i;
            while (jj <= max_value) {
                size_t cnt = (size_t)((max_value - jj) / step + 1);
                size_t vl = __riscv_vsetvl_e8m8(cnt);
                vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
                __riscv_vsse8_v_u8m8((uint8_t *)is_composite + jj, (ptrdiff_t)step, vone, vl);
                jj += step * (int)vl;
            }
        }
    }

    {
        int prime_centers = 0;

        for (i = 0; i < rows; ++i) {
            const int *row_ptr = src + i * src_stride;
            int *out_ptr = dst + i * dst_stride;
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;

            for (j = 0; j < cols; ++j) {
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < cols) ? (j + 1) : j;
                int r, c;
                int sum = 0;
                int center = row_ptr[j];
                unsigned int center_idx =
                    (center >= 0) ? (unsigned int)center : (unsigned int)(-(center + 1)) + 1u;

                if (center_idx > (unsigned int)max_value) {
                    center_idx %= (unsigned int)(max_value + 1);
                }
                if (center_idx >= 2u && !is_composite[center_idx]) {
                    ++prime_centers;
                }

                for (r = r0; r <= r1; ++r) {
                    const int *nbr_row = src + r * src_stride;
                    for (c = c0; c <= c1; ++c) {
                        int v = nbr_row[c];
                        unsigned int idx =
                            (v >= 0) ? (unsigned int)v : (unsigned int)(-(v + 1)) + 1u;

                        if (idx > (unsigned int)max_value) {
                            idx %= (unsigned int)(max_value + 1);
                        }
                        if (idx >= 2u && !is_composite[idx]) {
                            sum += v;
                        }
                    }
                }

                out_ptr[j] = sum;
            }
        }

        return prime_centers;
    }
}
