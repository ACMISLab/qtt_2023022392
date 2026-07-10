/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4907
 * Dataset record id: teacher::codenet_c00f9f846fc29d56_variant_a::grounded_direct_v1
 * sample_id: codenet_c00f9f846fc29d56_variant_a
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
long long stride_prime_weighted_reduce(const int *arr, int n, int stride, int gate, int *prime_hits) {
    if (prime_hits) {
        *prime_hits = 0;
    }
    if (!arr || n <= 0 || stride <= 0) {
        return 0;
    }

    long long total = 0;
    int idx = 0;
    while (idx < n) {
        int x = *(arr + idx);
        int is_prime = (x >= 2);
        int div = 2;

        while (is_prime && (long long)div * (long long)div <= (long long)x) {
            if (x % div == 0) {
                is_prime = 0;
            }
            div += 1;
        }

        if (is_prime) {
            if (x >= gate) {
                total += (long long)x * (long long)(idx + 1);
                if (prime_hits) {
                    *prime_hits += 1;
                }
            } else {
                total += x;
            }
        } else if ((idx & 1) && x < gate) {
            total -= x;
        }

        idx += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_prime_weighted_reduce(const int *arr, int n, int stride, int gate, int *prime_hits)
{
    if (prime_hits) {
        *prime_hits = 0;
    }
    if (!arr || n <= 0 || stride <= 0) {
        return 0;
    }

    size_t vlmax32 = __riscv_vsetvlmax_e32m1();
    size_t vlmax64 = __riscv_vsetvlmax_e64m2();
    vint64m2_t vtotal = __riscv_vmv_v_x_i64m2(0, vlmax64);
    vuint32m1_t vhits = __riscv_vmv_v_x_u32m1(0, vlmax32);

    int idx = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (idx < n) {
        int remaining = ((n - 1 - idx) / stride) + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vx = __riscv_vlse32_v_i32m1(arr + idx, byte_stride, vl);

        vbool32_t prime = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);

        vbool32_t eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vint32m1_t vx_and1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t even = __riscv_vmseq_vx_i32m1_b32(vx_and1, 0, vl);
        vbool32_t composite2 = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(eq2, vl), even, vl);
        prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(composite2, vl), vl);

        vbool32_t eq3 = __riscv_vmseq_vx_i32m1_b32(vx, 3, vl);
        vint32m1_t rem3 = __riscv_vrem_vx_i32m1(vx, 3, vl);
        vbool32_t div3 = __riscv_vmseq_vx_i32m1_b32(rem3, 0, vl);
        vbool32_t composite3 = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(eq3, vl), div3, vl);
        prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(composite3, vl), vl);

        for (int div = 5;; div += 6) {
            int64_t div_sq_64 = (int64_t)div * (int64_t)div;
            if (div_sq_64 > 0x7fffffffLL) {
                break;
            }
            int div_sq = (int)div_sq_64;

            vbool32_t ge_div_sq = __riscv_vmsge_vx_i32m1_b32(vx, div_sq, vl);
            vbool32_t need = __riscv_vmand_mm_b32(prime, ge_div_sq, vl);
            if (__riscv_vcpop_m_b32(need, vl) == 0) {
                break;
            }

            vint32m1_t rem = __riscv_vrem_vx_i32m1(vx, div, vl);
            vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
            vbool32_t comp = __riscv_vmand_mm_b32(need, div0, vl);
            prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(comp, vl), vl);

            int div2 = div + 2;
            int64_t div2_sq_64 = (int64_t)div2 * (int64_t)div2;
            if (div2_sq_64 > 0x7fffffffLL) {
                continue;
            }
            int div2_sq = (int)div2_sq_64;

            vbool32_t ge_div2_sq = __riscv_vmsge_vx_i32m1_b32(vx, div2_sq, vl);
            vbool32_t need2 = __riscv_vmand_mm_b32(prime, ge_div2_sq, vl);

            vint32m1_t rem2 = __riscv_vrem_vx_i32m1(vx, div2, vl);
            vbool32_t div0_2 = __riscv_vmseq_vx_i32m1_b32(rem2, 0, vl);
            vbool32_t comp2 = __riscv_vmand_mm_b32(need2, div0_2, vl);
            prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(comp2, vl), vl);
        }

        vbool32_t ge_gate = __riscv_vmsge_vx_i32m1_b32(vx, gate, vl);
        vbool32_t lt_gate = __riscv_vmslt_vx_i32m1_b32(vx, gate, vl);
        vbool32_t weight = __riscv_vmand_mm_b32(prime, ge_gate, vl);
        vbool32_t add_x = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(ge_gate, vl), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vid_stride = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
        vuint32m1_t cur_idx = __riscv_vadd_vx_u32m1(vid_stride, (uint32_t)idx, vl);
        vint32m1_t cur_idx_i32 = __riscv_vreinterpret_v_u32m1_i32m1(cur_idx);
        vint32m1_t cur_idx_and1 = __riscv_vand_vx_i32m1(cur_idx_i32, 1, vl);
        vbool32_t odd = __riscv_vmseq_vx_i32m1_b32(cur_idx_and1, 1, vl);
        vbool32_t nonprime = __riscv_vmnot_m_b32(prime, vl);
        vbool32_t sub_x = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(nonprime, odd, vl), lt_gate, vl);

        vuint32m1_t cur_idx_p1_u32 = __riscv_vadd_vx_u32m1(cur_idx, 1u, vl);
        vint32m1_t cur_idx_p1_i32 = __riscv_vreinterpret_v_u32m1_i32m1(cur_idx_p1_u32);
        vint64m2_t vweighted = __riscv_vwmul_vv_i64m2(vx, cur_idx_p1_i32, vl);
        vint64m2_t vx64 = __riscv_vsext_vf2_i64m2(vx, vl);
        vint64m2_t vnegx64 = __riscv_vneg_v_i64m2(vx64, vl);

        vtotal = __riscv_vadd_vv_i64m2_m(weight, vtotal, vweighted, vl);
        vtotal = __riscv_vadd_vv_i64m2_m(add_x, vtotal, vx64, vl);
        vtotal = __riscv_vadd_vv_i64m2_m(sub_x, vtotal, vnegx64, vl);
        vhits = __riscv_vadd_vx_u32m1_m(weight, vhits, 1u, vl);

        idx += (int)vl * stride;
    }

    vint64m1_t vtotal_sum = __riscv_vredsum_vs_i64m2_i64m1(vtotal, __riscv_vmv_v_x_i64m1(0, 1), vlmax64);
    long long total = (long long)__riscv_vmv_x_s_i64m1_i64(vtotal_sum);
    if (prime_hits) {
        vuint32m1_t vhits_sum = __riscv_vredsum_vs_u32m1_u32m1(vhits, __riscv_vmv_v_x_u32m1(0, vlmax32), vlmax32);
        *prime_hits = (int)__riscv_vmv_x_s_u32m1_u32(vhits_sum);
    }
    return total;
}
