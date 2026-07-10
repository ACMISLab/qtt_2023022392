/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6011
 * Dataset record id: teacher::codenet_2a83cf81474f616e_variant_a::whitelist_strict_v1
 * sample_id: codenet_2a83cf81474f616e_variant_a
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
int build_prime_mask_strided_sum(int *is_prime, const int *data, int n, int stride) {
    if (is_prime == 0 || data == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (n > 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= n / p; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j < n; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    int acc = 0;
    for (int i = 2; i < n; i += stride) {
        if (is_prime[i]) {
            acc += data[i];
        } else if ((i % 3) == 0) {
            acc -= data[i];
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_mask_strided_sum(int *is_prime, const int *data, int n, int stride)
{
    if (is_prime == 0 || data == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(is_prime + i, ones, vl);
        i += (int)vl;
    }
    is_prime[0] = 0;
    if (n > 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= n / p; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j < n; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    int acc = 0;
    if (n <= 2) {
        return acc;
    }

    int count = (n - 3) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int processed = 0; processed < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));

        const vint32m1_t vdata = __riscv_vlse32_v_i32m1((const int32_t *)(data + 2 + processed * stride), byte_stride, vl);
        const vint32m1_t vprime = __riscv_vlse32_v_i32m1((const int32_t *)(is_prime + 2 + processed * stride), byte_stride, vl);

        const vbool32_t m_prime = __riscv_vmsne_vx_i32m1_b32(vprime, 0, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)processed, vl);
        vidx = __riscv_vmul_vx_u32m1(vidx, (uint32_t)stride, vl);
        vidx = __riscv_vadd_vx_u32m1(vidx, 2u, vl);

        const vuint32m1_t q = __riscv_vdivu_vx_u32m1(vidx, 3u, vl);
        const vuint32m1_t q3 = __riscv_vmul_vx_u32m1(q, 3u, vl);
        const vuint32m1_t r = __riscv_vsub_vv_u32m1(vidx, q3, vl);
        const vbool32_t m_div3 = __riscv_vmseq_vx_u32m1_b32(r, 0u, vl);

        const vbool32_t m_sub = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_prime, vl), m_div3, vl);

        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vdata, m_prime, vl);
        const vint32m1_t vneg = __riscv_vmul_vx_i32m1(vdata, (int32_t)-1, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vneg, m_sub, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
        processed += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
