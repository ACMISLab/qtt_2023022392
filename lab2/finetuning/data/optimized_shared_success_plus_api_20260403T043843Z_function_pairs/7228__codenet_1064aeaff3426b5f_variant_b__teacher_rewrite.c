/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7228
 * Dataset record id: teacher::codenet_1064aeaff3426b5f_variant_b::grounded_direct_v1
 * sample_id: codenet_1064aeaff3426b5f_variant_b
 * split: test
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
int neighborhood_prime_sum_mask(const int *matrix, int rows, int cols, int stride, int *out, int out_stride) {
    if (!matrix || !out || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols) {
        return -1;
    }

    int prime_count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            out[r * out_stride + c] = 0;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *p = matrix + (r + dr) * stride + (c - 1);
                for (int k = 0; k < 3; ++k) {
                    sum += p[k];
                }
            }

            long long x = sum;
            if (x < 0) {
                x = -x;
            }

            int is_prime = 1;
            if (x < 2) {
                is_prime = 0;
            } else if (x == 2) {
                is_prime = 1;
            } else if ((x & 1LL) == 0) {
                is_prime = 0;
            } else {
                for (long long d = 3; d * d <= x; d += 2) {
                    if (x % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            if (is_prime) {
                out[r * out_stride + c] = sum;
                ++prime_count;
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_prime_sum_mask(const int *matrix, int rows, int cols, int stride, int *out, int out_stride)
{
    if (!matrix || !out || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols) {
        return -1;
    }

    int prime_count = 0;

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out + r * out_stride + c, zeros, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *top = matrix + (r - 1) * stride + (c - 1);
            const int *mid = matrix + r * stride + (c - 1);
            const int *bot = matrix + (r + 1) * stride + (c - 1);

            vint32m1_t t0 = __riscv_vle32_v_i32m1(top, vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(top + 1, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(top + 2, vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1(mid, vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(mid + 1, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + 2, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(bot, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(bot + 1, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + 2, vl);

            vint32m1_t top_sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            top_sum = __riscv_vadd_vv_i32m1(top_sum, t2, vl);

            vint32m1_t mid_sum = __riscv_vadd_vv_i32m1(m0, m1, vl);
            mid_sum = __riscv_vadd_vv_i32m1(mid_sum, m2, vl);

            vint32m1_t bot_sum = __riscv_vadd_vv_i32m1(b0, b1, vl);
            bot_sum = __riscv_vadd_vv_i32m1(bot_sum, b2, vl);

            vint32m1_t sum_vec = __riscv_vadd_vv_i32m1(top_sum, mid_sum, vl);
            sum_vec = __riscv_vadd_vv_i32m1(sum_vec, bot_sum, vl);

            vint64m2_t vsum64 = __riscv_vsext_vf2_i64m2(sum_vec, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vsum64, 0, vl);
            vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(vsum64, __riscv_vneg_v_i64m2(vsum64, vl), mneg, vl);

            vbool32_t m_is2 = __riscv_vmseq_vx_i64m2_b32(vabs, 2, vl);
            vbool32_t m_ge2 = __riscv_vmsgt_vx_i64m2_b32(vabs, 1, vl);

            vint64m2_t vand1 = __riscv_vand_vx_i64m2(vabs, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_i64m2_b32(vand1, 0, vl);
            m_odd = __riscv_vmand_mm_b32(m_odd, m_ge2, vl);

            vbool32_t m_gt2 = __riscv_vmsgt_vx_i64m2_b32(vabs, 2, vl);
            vbool32_t m_prime_odd = __riscv_vmand_mm_b32(m_odd, m_gt2, vl);

            vint64m1_t init_max = __riscv_vmv_v_x_i64m1(0, vl);
            long long max_x = __riscv_vmv_x_s_i64m1_i64(__riscv_vredmax_vs_i64m2_i64m1(vabs, init_max, vl));

            if (max_x >= 9) {
                for (long long d = 3; d * d <= max_x; d += 2) {
                    long long d2 = d * d;
                    vbool32_t m_cont = __riscv_vmsgt_vx_i64m2_b32(vabs, d2 - 1, vl);
                    vbool32_t m_do = __riscv_vmand_mm_b32(m_prime_odd, m_cont, vl);
                    if (__riscv_vcpop_m_b32(m_do, vl) == 0) {
                        break;
                    }

                    vint64m2_t vrem = __riscv_vrem_vx_i64m2(vabs, d, vl);
                    vbool32_t m_div = __riscv_vmseq_vx_i64m2_b32(vrem, 0, vl);
                    vbool32_t m_kill = __riscv_vmand_mm_b32(m_do, m_div, vl);
                    m_prime_odd = __riscv_vmand_mm_b32(m_prime_odd, __riscv_vmnot_m_b32(m_kill, vl), vl);
                }
            }

            vbool32_t m_prime = __riscv_vmor_mm_b32(m_is2, m_prime_odd, vl);
            prime_count += (int)__riscv_vcpop_m_b32(m_prime, vl);

            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(sum_vec, 0, __riscv_vmnot_m_b32(m_prime, vl), vl);
            __riscv_vse32_v_i32m1(out + r * out_stride + c, vout, vl);

            c += (int)vl;
        }
    }

    return prime_count;
}
