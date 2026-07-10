/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0324
 * Dataset record id: teacher::codenet_026bf5aa4bf15329_variant_b::grounded_direct_v1
 * sample_id: codenet_026bf5aa4bf15329_variant_b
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
int matrix_neighborhood_digit_sum(const long long *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int total = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            long long v = src[rr * src_stride + cc];
                            unsigned long long u = (v < 0) ? (unsigned long long)(-(v + 1)) + 1ULL : (unsigned long long)v;
                            int digits = 1;
                            while (u >= 10ULL) {
                                u /= 10ULL;
                                digits++;
                            }
                            total += digits;
                        }
                        cc++;
                    }
                }
                rr++;
            }
            dst[r * dst_stride + c] = total;
            c++;
        }
        r++;
    }
    return rows * cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighborhood_digit_sum(const long long *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    static const unsigned long long p10[18] = {
        10ULL,
        100ULL,
        1000ULL,
        10000ULL,
        100000ULL,
        1000000ULL,
        10000000ULL,
        100000000ULL,
        1000000000ULL,
        10000000000ULL,
        100000000000ULL,
        1000000000000ULL,
        10000000000000ULL,
        100000000000000ULL,
        1000000000000000ULL,
        10000000000000000ULL,
        100000000000000000ULL,
        1000000000000000000ULL,
    };

    int r = 0;
    while (r < rows) {
        if (r > 0 && (r + 1) < rows && cols > 2) {
            int c = 0;

            for (int edge = 0; edge < 2; ++edge) {
                int cc = edge ? (cols - 1) : 0;
                int total = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    int c2 = cc - 1;
                    if (rr >= 0 && rr < rows) {
                        while (c2 <= cc + 1) {
                            if (c2 >= 0 && c2 < cols) {
                                long long v = src[rr * src_stride + c2];
                                unsigned long long u =
                                    (v < 0) ? (unsigned long long)(-(v + 1)) + 1ULL : (unsigned long long)v;
                                int digits = 1;
                                while (u >= 10ULL) {
                                    u /= 10ULL;
                                    digits++;
                                }
                                total += digits;
                            }
                            c2++;
                        }
                    }
                }
                dst[r * dst_stride + cc] = total;
            }

            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(cols - 1 - c));
                vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vl);

                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    const long long *base = src + rr * src_stride + c;
                    vint64m2_t vleft = __riscv_vle64_v_i64m2((const void *)(base - 1), vl);
                    vint64m2_t vmid = __riscv_vle64_v_i64m2((const void *)(base), vl);
                    vint64m2_t vright = __riscv_vle64_v_i64m2((const void *)(base + 1), vl);

                    vint64m2_t s_left = __riscv_vsra_vx_i64m2(vleft, 63, vl);
                    vint64m2_t s_mid = __riscv_vsra_vx_i64m2(vmid, 63, vl);
                    vint64m2_t s_right = __riscv_vsra_vx_i64m2(vright, 63, vl);

                    vuint64m2_t u_left = __riscv_vreinterpret_v_i64m2_u64m2(
                        __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vleft, s_left, vl), s_left, vl));
                    vuint64m2_t u_mid = __riscv_vreinterpret_v_i64m2_u64m2(
                        __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vmid, s_mid, vl), s_mid, vl));
                    vuint64m2_t u_right = __riscv_vreinterpret_v_i64m2_u64m2(
                        __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vright, s_right, vl), s_right, vl));

                    vint32m1_t d_left = __riscv_vmv_v_x_i32m1(1, vl);
                    vint32m1_t d_mid = __riscv_vmv_v_x_i32m1(1, vl);
                    vint32m1_t d_right = __riscv_vmv_v_x_i32m1(1, vl);

                    for (int t = 0; t < 18; ++t) {
                        d_left = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u64m2_b32(u_left, p10[t], vl), d_left, 1, vl);
                        d_mid = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u64m2_b32(u_mid, p10[t], vl), d_mid, 1, vl);
                        d_right =
                            __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u64m2_b32(u_right, p10[t], vl), d_right, 1, vl);
                    }

                    vtotal = __riscv_vadd_vv_i32m1(vtotal, d_left, vl);
                    vtotal = __riscv_vadd_vv_i32m1(vtotal, d_mid, vl);
                    vtotal = __riscv_vadd_vv_i32m1(vtotal, d_right, vl);
                }

                __riscv_vse32_v_i32m1((void *)(dst + r * dst_stride + c), vtotal, vl);
                c += (int)vl;
            }
        } else {
            int c = 0;
            while (c < cols) {
                int total = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    if (rr >= 0 && rr < rows) {
                        int cc = c - 1;
                        while (cc <= c + 1) {
                            if (cc >= 0 && cc < cols) {
                                long long v = src[rr * src_stride + cc];
                                unsigned long long u =
                                    (v < 0) ? (unsigned long long)(-(v + 1)) + 1ULL : (unsigned long long)v;
                                int digits = 1;
                                while (u >= 10ULL) {
                                    u /= 10ULL;
                                    digits++;
                                }
                                total += digits;
                            }
                            cc++;
                        }
                    }
                    rr++;
                }
                dst[r * dst_stride + c] = total;
                c++;
            }
        }

        r++;
    }

    return rows * cols;
}
