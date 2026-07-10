/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4582
 * Dataset record id: teacher::codenet_b16339789728adab_variant_a::grounded_direct_v1
 * sample_id: codenet_b16339789728adab_variant_a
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
int odd_prime_stride_score(int n, int stride, unsigned char *flag, const int *arr) {
    if (n <= 0 || stride <= 0 || flag == 0 || arr == 0) {
        return 0;
    }

    int maxv = n + 2;
    for (int i = 0; i <= maxv; ++i) {
        flag[i] = 1;
    }
    if (maxv >= 0) flag[0] = 0;
    if (maxv >= 1) flag[1] = 0;

    for (int i = 4; i <= maxv; i += 2) {
        flag[i] = 0;
    }

    for (int p = 3; p <= maxv / p; p += 2) {
        if (flag[p]) {
            int start = p * p;
            for (int j = start; j <= maxv; j += 2 * p) {
                flag[j] = 0;
            }
        }
    }

    int score = 0;
    int used = 0;
    for (int idx = 0; idx < n; idx += stride) {
        int probe = idx + 2;
        int v = arr[idx];
        if (probe <= maxv && flag[probe]) {
            score += v;
            used += 1;
        } else if ((idx & 1) == 0) {
            score -= v;
        } else {
            score += v / 3;
        }
    }

    return used > 0 ? score / used : score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int odd_prime_stride_score(int n, int stride, unsigned char *flag, const int *arr)
{
    if (n <= 0 || stride <= 0 || flag == 0 || arr == 0) {
        return 0;
    }

    int maxv = n + 2;
    for (int i = 0; i <= maxv; ++i) {
        flag[i] = 1;
    }
    if (maxv >= 0) flag[0] = 0;
    if (maxv >= 1) flag[1] = 0;

    for (int i = 4; i <= maxv; i += 2) {
        flag[i] = 0;
    }

    for (int p = 3; p <= maxv / p; p += 2) {
        if (flag[p]) {
            int start = p * p;
            for (int j = start; j <= maxv; j += 2 * p) {
                flag[j] = 0;
            }
        }
    }

    int score = 0;
    int used = 0;
    const int count = 1 + (n - 1) / stride;
    const ptrdiff_t arr_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const ptrdiff_t flag_byte_stride = (ptrdiff_t)stride;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vlmax);

    vint32m1_t score_acc = vzero32;
    vint32m1_t used_acc = vzero32;

    const int stride_even = (stride & 1) == 0;

    for (int t = 0; t < count; t += (int)vlmax) {
        size_t remaining = (size_t)(count - t);
        size_t chunk = remaining < vlmax ? remaining : vlmax;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)chunk, vlmax);

        const int32_t *abase = (const int32_t *)arr + (ptrdiff_t)t * (ptrdiff_t)stride;
        vint32m1_t vsrc = __riscv_vlse32_v_i32m1_m(m_active, abase, arr_byte_stride, vlmax);

        const uint8_t *fbase = (const uint8_t *)flag + (ptrdiff_t)t * (ptrdiff_t)stride + 2;
        vuint8mf4_t vflag = __riscv_vlse8_v_u8mf4_m(m_active, fbase, flag_byte_stride, vlmax);
        vbool32_t m_prime = __riscv_vmsne_vx_u8mf4_b32(vflag, (uint8_t)0, vlmax);
        m_prime = __riscv_vmand_mm_b32(m_prime, m_active, vlmax);

        vbool32_t m_nonprime = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_prime, vlmax), m_active, vlmax);

        used_acc = __riscv_vadd_vv_i32m1(used_acc, __riscv_vmerge_vvm_i32m1(vzero32, vone32, m_prime, vlmax), vlmax);
        score_acc = __riscv_vadd_vv_i32m1(score_acc, __riscv_vmerge_vvm_i32m1(vzero32, vsrc, m_prime, vlmax), vlmax);

        if (stride_even) {
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vsrc, vlmax);
            score_acc = __riscv_vadd_vv_i32m1(score_acc, __riscv_vmerge_vvm_i32m1(vzero32, vneg, m_nonprime, vlmax), vlmax);
        } else {
            vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vidx, (uint32_t)t, vlmax);
            vbool32_t m_even =
                __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(vstep, 1u, vlmax), 0u, vlmax);

            vbool32_t m_nonprime_even = __riscv_vmand_mm_b32(m_nonprime, m_even, vlmax);
            vbool32_t m_nonprime_odd =
                __riscv_vmand_mm_b32(m_nonprime, __riscv_vmnot_m_b32(m_even, vlmax), vlmax);

            vint32m1_t vneg = __riscv_vneg_v_i32m1(vsrc, vlmax);
            score_acc = __riscv_vadd_vv_i32m1(
                score_acc, __riscv_vmerge_vvm_i32m1(vzero32, vneg, m_nonprime_even, vlmax), vlmax);

            vint32m1_t vsign = __riscv_vsra_vx_i32m1(vsrc, 31, vlmax);
            vint32m1_t vabs = __riscv_vxor_vv_i32m1(vsrc, vsign, vlmax);
            vabs = __riscv_vsub_vv_i32m1(vabs, vsign, vlmax);
            vuint32m1_t vabs_u = __riscv_vreinterpret_v_i32m1_u32m1(vabs);
            vuint32m1_t qmag_u = __riscv_vmulhu_vx_u32m1(vabs_u, 0xAAAAAAABu, vlmax);
            qmag_u = __riscv_vsrl_vx_u32m1(qmag_u, 1, vlmax);
            vint32m1_t qmag = __riscv_vreinterpret_v_u32m1_i32m1(qmag_u);
            vint32m1_t vdiv3 = __riscv_vxor_vv_i32m1(qmag, vsign, vlmax);
            vdiv3 = __riscv_vsub_vv_i32m1(vdiv3, vsign, vlmax);

            score_acc = __riscv_vadd_vv_i32m1(
                score_acc, __riscv_vmerge_vvm_i32m1(vzero32, vdiv3, m_nonprime_odd, vlmax), vlmax);
        }
    }

    vint32m1_t red_score = __riscv_vredsum_vs_i32m1_i32m1(score_acc, vzero32, vlmax);
    vint32m1_t red_used = __riscv_vredsum_vs_i32m1_i32m1(used_acc, vzero32, vlmax);
    score = __riscv_vmv_x_s_i32m1_i32(red_score);
    used = __riscv_vmv_x_s_i32m1_i32(red_used);

    return used > 0 ? score / used : score;
}
