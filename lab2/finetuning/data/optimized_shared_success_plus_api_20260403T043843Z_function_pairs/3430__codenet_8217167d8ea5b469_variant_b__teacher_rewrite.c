/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3430
 * Dataset record id: teacher::codenet_8217167d8ea5b469_variant_b::grounded_direct_v1
 * sample_id: codenet_8217167d8ea5b469_variant_b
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
void prime_window_energy(const int *matrix, int rows, int cols, int stride,
                         int *energy, int energy_stride, int max_value)
{
    int limit = max_value;
    if (limit < 2) {
        limit = 2;
    }
    if (limit > 4095) {
        limit = 4095;
    }

    unsigned char is_prime[4096];
    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int p = 2; p * p <= limit; ++p) {
        if (is_prime[p]) {
            for (int k = p * p; k <= limit; k += p) {
                is_prime[k] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += 8) {
        int r_end = br + 8;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 8) {
            int c_end = bc + 8;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int score = 0;
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = matrix + rr * stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            int v = row_ptr[cc];
                            if (v >= 2 && v <= limit && is_prime[v]) {
                                score += 1;
                            }
                        }
                    }

                    energy[r * energy_stride + c] = score;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_window_energy(const int *matrix, int rows, int cols, int stride, int *energy, int energy_stride, int max_value)
{
    int limit = max_value;
    if (limit < 2) {
        limit = 2;
    }
    if (limit > 4095) {
        limit = 4095;
    }

    uint32_t is_prime[4096];
    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int p = 2; p * p <= limit; ++p) {
        if (is_prime[p]) {
            for (int k = p * p; k <= limit; k += p) {
                is_prime[k] = 0;
            }
        }
    }

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows > 0) {
        int r = 0;
        for (int c = 0; c < cols; ++c) {
            int score = 0;
            int r0 = 0;
            int r1 = (rows > 1) ? 1 : 0;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = matrix + rr * stride;
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = row_ptr[cc];
                    if (v >= 2 && v <= limit && is_prime[v]) {
                        score += 1;
                    }
                }
            }
            energy[r * energy_stride + c] = score;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m1_s = matrix + (r - 1) * stride;
        const int *row_0_s = matrix + r * stride;
        const int *row_p1_s = matrix + (r + 1) * stride;
        int *out_row_s = energy + r * energy_stride;

        if (cols > 0) {
            int c = 0;
            int score = 0;
            int c0 = 0;
            int c1 = (cols > 1) ? 1 : 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                const int *row_ptr = matrix + rr * stride;
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = row_ptr[cc];
                    if (v >= 2 && v <= limit && is_prime[v]) {
                        score += 1;
                    }
                }
            }
            out_row_s[c] = score;
        }

        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                int remaining = (cols - 1) - c;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                const int32_t *row_m1 = (const int32_t *)(row_m1_s + c - 1);
                const int32_t *row_0 = (const int32_t *)(row_0_s + c - 1);
                const int32_t *row_p1 = (const int32_t *)(row_p1_s + c - 1);

                vint32m1_t v00 = __riscv_vle32_v_i32m1(row_m1, vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);
                vint32m1_t v02 = __riscv_vle32_v_i32m1(row_m1 + 2, vl);

                vint32m1_t v10 = __riscv_vle32_v_i32m1(row_0, vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1(row_0 + 1, vl);
                vint32m1_t v12 = __riscv_vle32_v_i32m1(row_0 + 2, vl);

                vint32m1_t v20 = __riscv_vle32_v_i32m1(row_p1, vl);
                vint32m1_t v21 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);
                vint32m1_t v22 = __riscv_vle32_v_i32m1(row_p1 + 2, vl);

                vbool32_t m00 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v00, 2, vl),
                                                     __riscv_vmsle_vx_i32m1_b32(v00, limit, vl), vl);
                vbool32_t m01 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v01, 2, vl),
                                                     __riscv_vmsle_vx_i32m1_b32(v01, limit, vl), vl);
                vbool32_t m02 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v02, 2, vl),
                                                     __riscv_vmsle_vx_i32m1_b32(v02, limit, vl), vl);

                vbool32_t m10 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v10, 2, vl),
                                                     __riscv_vmsle_vx_i32m1_b32(v10, limit, vl), vl);
                vbool32_t m11 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v11, 2, vl),
                                                     __riscv_vmsle_vx_i32m1_b32(v11, limit, vl), vl);
                vbool32_t m12 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v12, 2, vl),
                                                     __riscv_vmsle_vx_i32m1_b32(v12, limit, vl), vl);

                vbool32_t m20 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v20, 2, vl),
                                                     __riscv_vmsle_vx_i32m1_b32(v20, limit, vl), vl);
                vbool32_t m21 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v21, 2, vl),
                                                     __riscv_vmsle_vx_i32m1_b32(v21, limit, vl), vl);
                vbool32_t m22 = __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(v22, 2, vl),
                                                     __riscv_vmsle_vx_i32m1_b32(v22, limit, vl), vl);

                vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);
                vuint32m1_t off00 = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(v00, 0, vl), limit, vl)), 2, vl);
                vuint32m1_t off01 = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(v01, 0, vl), limit, vl)), 2, vl);
                vuint32m1_t off02 = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(v02, 0, vl), limit, vl)), 2, vl);

                vuint32m1_t off10 = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(v10, 0, vl), limit, vl)), 2, vl);
                vuint32m1_t off11 = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(v11, 0, vl), limit, vl)), 2, vl);
                vuint32m1_t off12 = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(v12, 0, vl), limit, vl)), 2, vl);

                vuint32m1_t off20 = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(v20, 0, vl), limit, vl)), 2, vl);
                vuint32m1_t off21 = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(v21, 0, vl), limit, vl)), 2, vl);
                vuint32m1_t off22 = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(v22, 0, vl), limit, vl)), 2, vl);

                off00 = __riscv_vadd_vv_u32m1_m(m00, vzero, off00, vl);
                off01 = __riscv_vadd_vv_u32m1_m(m01, vzero, off01, vl);
                off02 = __riscv_vadd_vv_u32m1_m(m02, vzero, off02, vl);

                off10 = __riscv_vadd_vv_u32m1_m(m10, vzero, off10, vl);
                off11 = __riscv_vadd_vv_u32m1_m(m11, vzero, off11, vl);
                off12 = __riscv_vadd_vv_u32m1_m(m12, vzero, off12, vl);

                off20 = __riscv_vadd_vv_u32m1_m(m20, vzero, off20, vl);
                off21 = __riscv_vadd_vv_u32m1_m(m21, vzero, off21, vl);
                off22 = __riscv_vadd_vv_u32m1_m(m22, vzero, off22, vl);

                vuint32m1_t p00 = __riscv_vloxei32_v_u32m1((const uint32_t *)is_prime, off00, vl);
                vuint32m1_t p01 = __riscv_vloxei32_v_u32m1((const uint32_t *)is_prime, off01, vl);
                vuint32m1_t p02 = __riscv_vloxei32_v_u32m1((const uint32_t *)is_prime, off02, vl);

                vuint32m1_t p10 = __riscv_vloxei32_v_u32m1((const uint32_t *)is_prime, off10, vl);
                vuint32m1_t p11 = __riscv_vloxei32_v_u32m1((const uint32_t *)is_prime, off11, vl);
                vuint32m1_t p12 = __riscv_vloxei32_v_u32m1((const uint32_t *)is_prime, off12, vl);

                vuint32m1_t p20 = __riscv_vloxei32_v_u32m1((const uint32_t *)is_prime, off20, vl);
                vuint32m1_t p21 = __riscv_vloxei32_v_u32m1((const uint32_t *)is_prime, off21, vl);
                vuint32m1_t p22 = __riscv_vloxei32_v_u32m1((const uint32_t *)is_prime, off22, vl);

                vuint32m1_t vsum = __riscv_vadd_vv_u32m1(p00, p01, vl);
                vsum = __riscv_vadd_vv_u32m1(vsum, p02, vl);
                vsum = __riscv_vadd_vv_u32m1(vsum, p10, vl);
                vsum = __riscv_vadd_vv_u32m1(vsum, p11, vl);
                vsum = __riscv_vadd_vv_u32m1(vsum, p12, vl);
                vsum = __riscv_vadd_vv_u32m1(vsum, p20, vl);
                vsum = __riscv_vadd_vv_u32m1(vsum, p21, vl);
                vsum = __riscv_vadd_vv_u32m1(vsum, p22, vl);

                __riscv_vse32_v_u32m1((uint32_t *)(out_row_s + c), vsum, vl);

                c += (int)vl;
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int score = 0;
            int c0 = c - 1;
            int c1 = c;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                const int *row_ptr = matrix + rr * stride;
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = row_ptr[cc];
                    if (v >= 2 && v <= limit && is_prime[v]) {
                        score += 1;
                    }
                }
            }
            out_row_s[c] = score;
        }
    }

    if (rows > 1) {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int score = 0;
            int r0 = (rows > 1) ? (rows - 2) : 0;
            int r1 = rows - 1;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = matrix + rr * stride;
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = row_ptr[cc];
                    if (v >= 2 && v <= limit && is_prime[v]) {
                        score += 1;
                    }
                }
            }
            energy[r * energy_stride + c] = score;
        }
    }
}
