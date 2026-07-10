/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0555
 * Dataset record id: teacher::codenet_12c78ed4547767b3_variant_a::grounded_direct_v1
 * sample_id: codenet_12c78ed4547767b3_variant_a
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
int count_selected_primes_stride(const int *src, int n, int stride, int *prefix_count, int *prefix_sum)
{
    int count = 0;
    int sum = 0;

    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int x = src[i * stride];
        int is_prime = 1;

        if (x < 2) {
            is_prime = 0;
        } else if (x == 2 || x == 3) {
            is_prime = 1;
        } else if ((x & 1) == 0) {
            is_prime = 0;
        } else {
            for (int d = 3; d <= x / d; d += 2) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        if (is_prime) {
            count += 1;
            sum += x;
        }

        prefix_count[i] = count;
        if (prefix_sum) {
            prefix_sum[i] = sum;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_selected_primes_stride(const int *src, int n, int stride, int *prefix_count, int *prefix_sum)
{
    int count = 0;
    int sum = 0;

    if (n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * stride, byte_stride, vl);
        vint32m1_t vx_lsb = __riscv_vand_vx_i32m1(vx, 1, vl);

        vbool32_t ge2 = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);
        vbool32_t eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t even = __riscv_vmseq_vx_i32m1_b32(vx_lsb, 0, vl);
        vbool32_t not_even = __riscv_vmnot_m_b32(even, vl);
        vbool32_t ok_odd_or2 = __riscv_vmor_mm_b32(eq2, not_even, vl);

        vbool32_t prime = __riscv_vmand_mm_b32(ge2, ok_odd_or2, vl);
        vbool32_t gt3 = __riscv_vmsgt_vx_i32m1_b32(vx, 3, vl);
        vbool32_t active = __riscv_vmand_mm_b32(prime, gt3, vl);

        for (int d = 3; ; d += 2) {
            int dd = d * d;
            vbool32_t ge_dd = __riscv_vmsge_vx_i32m1_b32(vx, dd, vl);
            vbool32_t need = __riscv_vmand_mm_b32(active, ge_dd, vl);
            if (__riscv_vcpop_m_b32(need, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t composite = __riscv_vmand_mm_b32(need, div0, vl);
            prime = __riscv_vmandn_mm_b32(prime, composite, vl);
            active = __riscv_vmandn_mm_b32(active, composite, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t v_inc_count = __riscv_vmerge_vvm_i32m1(vzero, vone, prime, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t v_pre_count = v_inc_count;
        for (size_t off = 1; off < vl; off <<= 1) {
            vuint32m1_t idx = __riscv_vsub_vx_u32m1(vid, off, vl);
            vint32m1_t shifted = __riscv_vrgather_vv_i32m1(v_pre_count, idx, vl);
            v_pre_count = __riscv_vadd_vv_i32m1(v_pre_count, shifted, vl);
        }

        vint32m1_t v_out_count = __riscv_vadd_vx_i32m1(v_pre_count, count, vl);
        __riscv_vse32_v_i32m1(prefix_count + i, v_out_count, vl);

        if (prefix_sum) {
            vint32m1_t v_inc_sum = __riscv_vmerge_vvm_i32m1(vzero, vx, prime, vl);
            vint32m1_t v_pre_sum = v_inc_sum;
            for (size_t off = 1; off < vl; off <<= 1) {
                vuint32m1_t idx = __riscv_vsub_vx_u32m1(vid, off, vl);
                vint32m1_t shifted = __riscv_vrgather_vv_i32m1(v_pre_sum, idx, vl);
                v_pre_sum = __riscv_vadd_vv_i32m1(v_pre_sum, shifted, vl);
            }
            vint32m1_t v_out_sum = __riscv_vadd_vx_i32m1(v_pre_sum, sum, vl);
            __riscv_vse32_v_i32m1(prefix_sum + i, v_out_sum, vl);

            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v_inc_sum, vzero, vl);
            sum += __riscv_vmv_x_s_i32m1_i32(red);
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v_inc_count, vzero, vl);
        count += __riscv_vmv_x_s_i32m1_i32(red);

        i += (int)vl;
    }

    return count;
}
