/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2043
 * Dataset record id: teacher::codenet_499c31d5cd885c43_variant_a::grounded_direct_v1
 * sample_id: codenet_499c31d5cd885c43_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int sum_probable_primes_strided(const int *data, int length, int stride, int *selected_count)
{
    int sum = 0;
    int count = 0;

    for (int i = 0; i < length; ++i) {
        int n = data[i * stride];
        if (n < 2) {
            continue;
        }
        if (n == 2) {
            sum += n;
            count += 1;
            continue;
        }
        if ((n & 1) == 0) {
            continue;
        }

        int composite = 0;
        for (int d = 3; d <= n / d; d += 2) {
            if (n % d == 0) {
                composite = 1;
                break;
            }
        }

        if (!composite) {
            sum += n;
            count += 1;
        }
    }

    if (selected_count != 0) {
        *selected_count = count;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_probable_primes_strided(const int *data, int length, int stride, int *selected_count)
{
    int sum = 0;
    int count = 0;

    if (length <= 0) {
        if (selected_count != 0) {
            *selected_count = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= length; i += (int)vlmax) {
        size_t vl = vlmax;
        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vn = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_prime = __riscv_vmseq_vx_i32m1_b32(vn, 2, vl);

        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(vn, 2, vl);
        vint32m1_t vodd = __riscv_vand_vx_i32m1(vn, 1, vl);
        vbool32_t m_odd = __riscv_vmseq_vx_i32m1_b32(vodd, 1, vl);
        vbool32_t still_prime = __riscv_vmand_mm_b32(m_gt2, m_odd, vl);

        for (int d = 3;; d += 2) {
            long long d2_ll = (long long)d * (long long)d;
            if (d2_ll > 0x7fffffffLL) {
                break;
            }
            int d2 = (int)d2_ll;

            vbool32_t m_lt_d2 = __riscv_vmslt_vx_i32m1_b32(vn, d2, vl);
            vbool32_t m_ge_d2 = __riscv_vmnot_m_b32(m_lt_d2, vl);
            vbool32_t m_need = __riscv_vmand_mm_b32(still_prime, m_ge_d2, vl);
            if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vn, d, vl);
            vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_comp = __riscv_vmand_mm_b32(m_need, m_div, vl);
            vbool32_t m_not_comp = __riscv_vmnot_m_b32(m_comp, vl);
            still_prime = __riscv_vmand_mm_b32(still_prime, m_not_comp, vl);

            if (__riscv_vcpop_m_b32(still_prime, vl) == 0) {
                break;
            }
        }

        m_prime = __riscv_vmor_mm_b32(m_prime, still_prime, vl);
        vsum = __riscv_vadd_vv_i32m1_m(m_prime, vsum, vn, vl);
        vcount = __riscv_vadd_vx_i32m1_m(m_prime, vcount, 1, vl);
    }

    {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        vint32m1_t vc = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
        sum = __riscv_vmv_x_s_i32m1_i32(vs);
        count = __riscv_vmv_x_s_i32m1_i32(vc);
    }

    for (; i < length; ++i) {
        int n = data[i * stride];
        if (n < 2) {
            continue;
        }
        if (n == 2) {
            sum += n;
            count += 1;
            continue;
        }
        if ((n & 1) == 0) {
            continue;
        }

        int composite = 0;
        for (int d = 3; d <= n / d; d += 2) {
            if (n % d == 0) {
                composite = 1;
                break;
            }
        }

        if (!composite) {
            sum += n;
            count += 1;
        }
    }

    if (selected_count != 0) {
        *selected_count = count;
    }

    return sum;
}
