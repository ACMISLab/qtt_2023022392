/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7079
 * Dataset record id: teacher::codenet_c3f7d4bd9852d45a_variant_a::grounded_direct_v1
 * sample_id: codenet_c3f7d4bd9852d45a_variant_a
 * split: val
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
int build_prime_prefix_stride(const int *data, int n, int stride, int threshold, int *prefix_count, long long *selected_sum) {
    if (data == 0 || prefix_count == 0 || n < 0 || stride <= 0) {
        return -1;
    }

    prefix_count[0] = 0;
    long long sum = 0;

    for (int i = 0; i < n; ++i) {
        int value = data[i * stride];
        int is_prime = (value > 1) ? 1 : 0;

        for (int d = 2; d <= value / d && is_prime; ++d) {
            if (value % d == 0) {
                is_prime = 0;
            }
        }

        if (is_prime && value >= threshold) {
            prefix_count[i + 1] = prefix_count[i] + 1;
            sum += value;
        } else {
            prefix_count[i + 1] = prefix_count[i];
        }
    }

    if (selected_sum != 0) {
        *selected_sum = sum;
    }

    return prefix_count[n];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_prefix_stride(const int *data, int n, int stride, int threshold, int *prefix_count, long long *selected_sum)
{
    if (data == 0 || prefix_count == 0 || n < 0 || stride <= 0) {
        return -1;
    }

    prefix_count[0] = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int base_count = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vvals = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * stride, byte_stride, vl);

        vbool32_t m_prime = __riscv_vmsgt_vx_i32m1_b32(vvals, 1, vl);
        for (int d = 2;; ++d) {
            vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vvals, d, vl);
            vbool32_t m_cont = __riscv_vmsge_vx_i32m1_b32(vdiv, d, vl);
            vbool32_t m_do = __riscv_vmand_mm_b32(m_prime, m_cont, vl);
            if (__riscv_vcpop_m_b32(m_do, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vvals, d, vl);
            vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_kill = __riscv_vmand_mm_b32(m_do, m_div, vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_kill, vl), vl);
        }

        vbool32_t m_thr = __riscv_vmsge_vx_i32m1_b32(vvals, threshold, vl);
        vbool32_t m_sel = __riscv_vmand_mm_b32(m_prime, m_thr, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vscan = __riscv_vmerge_vvm_i32m1(vzero, vone, m_sel, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vscan, offset, vl);
            vscan = __riscv_vadd_vv_i32m1(vscan, vshift, vl);
        }

        vint32m1_t vbase = __riscv_vmv_v_x_i32m1(base_count, vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vscan, vbase, vl);
        __riscv_vse32_v_i32m1(prefix_count + i + 1, vout, vl);

        if (selected_sum != 0) {
            vint32m1_t vsel32 = __riscv_vmerge_vvm_i32m1(vzero, vvals, m_sel, vl);
            vint64m2_t vsel64 = __riscv_vsext_vf2_i64m2(vsel32, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, vsel64, vl);
        }

        base_count += (int)__riscv_vcpop_m_b32(m_sel, vl);
        i += (int)vl;
    }

    if (selected_sum != 0) {
        size_t vlred = __riscv_vsetvl_e64m2(vlmax);
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlred);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlred);
        *selected_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    return base_count;
}
