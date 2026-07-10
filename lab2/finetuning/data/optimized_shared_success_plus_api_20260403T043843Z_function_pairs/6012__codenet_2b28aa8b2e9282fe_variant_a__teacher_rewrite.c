/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6012
 * Dataset record id: teacher::codenet_2b28aa8b2e9282fe_variant_a::whitelist_strict_v1
 * sample_id: codenet_2b28aa8b2e9282fe_variant_a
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
int sieve_stride_conditional_reduce(const int *input, int n, int stride, int threshold, int *mask) {
    if (n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }
    mask[0] = 0;
    if (n > 1) {
        mask[1] = 0;
    }

    for (int i = 2; i * i < n; ++i) {
        if (mask[i]) {
            for (int j = i * i; j < n; j += i) {
                mask[j] = 0;
            }
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; i += stride) {
        int x = input[i];
        if (mask[i]) {
            if (x >= threshold) {
                sum += (long long)x * (i + 1);
            } else {
                sum += x;
            }
        } else {
            if ((i & 1) == 0) {
                sum -= x;
            } else if (x < 0) {
                sum += -x;
            }
        }
    }

    for (int i = 1; i < n; ++i) {
        if (mask[i] == 0 && mask[i - 1] != 0) {
            mask[i] = -1;
        }
    }

    return (int)sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_conditional_reduce(const int *input, int n, int stride, int threshold, int *mask)
{
    if (n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(mask + i, ones, vl);
        i += (int)vl;
    }
    mask[0] = 0;
    if (n > 1) {
        mask[1] = 0;
    }

    for (int i = 2; i * i < n; ++i) {
        if (mask[i]) {
            for (int j = i * i; j < n; j += i) {
                mask[j] = 0;
            }
        }
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    const size_t count = ((size_t)(n - 1) / (size_t)stride) + 1;
    const long byte_stride = (long)stride * (long)sizeof(int);

    for (size_t k = 0; k < count;) {
        size_t vl = __riscv_vsetvl_e32m1(count - k);
        size_t base = k * (size_t)stride;

        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(const void *)(input + base), byte_stride, vl);
        vint32m1_t vm = __riscv_vlse32_v_i32m1((const int32_t *)(const void *)(mask + base), byte_stride, vl);

        vbool32_t m_prime = __riscv_vmsne_vx_i32m1_b32(vm, 0, vl);
        vbool32_t m_ge_thr = __riscv_vmsge_vx_i32m1_b32(vx, threshold, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(voff, (uint32_t)base, vl);
        vuint32m1_t vidx1 = __riscv_vadd_vx_u32m1(vidx, 1u, vl);
        vuint32m1_t vidx_and1 = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vidx_and1, 0u, vl);

        vbool32_t m_x_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vbool32_t m_nonprime = __riscv_vmnot_m_b32(m_prime, vl);
        vbool32_t m_np_add = __riscv_vmand_mm_b32(m_nonprime, __riscv_vmor_mm_b32(m_even, m_x_neg, vl), vl);

        vint32m1_t idx1_s = __riscv_vreinterpret_v_u32m1_i32m1(vidx1);
        vint64m2_t vx64 = __riscv_vsext_vf2_i64m2(vx, vl);
        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vx, idx1_s, vl);
        vint64m2_t vprime = __riscv_vmerge_vvm_i64m2(vx64, vprod, m_ge_thr, vl);
        vint64m2_t vnegx = __riscv_vneg_v_i64m2(vx64, vl);

        vint64m2_t vcontrib = __riscv_vmv_v_x_i64m2(0, vl);
        vcontrib = __riscv_vmerge_vvm_i64m2(vcontrib, vprime, m_prime, vl);
        vcontrib = __riscv_vmerge_vvm_i64m2(vcontrib, vnegx, m_np_add, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vl);

        k += vl;
    }

    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax));

    for (int i = 1; i < n; ++i) {
        if (mask[i] == 0 && mask[i - 1] != 0) {
            mask[i] = -1;
        }
    }

    return (int)sum;
}
