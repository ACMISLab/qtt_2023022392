/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1938
 * Dataset record id: teacher::codenet_458c17241dd0e8a8_variant_a::grounded_direct_v1
 * sample_id: codenet_458c17241dd0e8a8_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int gather_prime_weighted_updates(const unsigned char *isprime,
                                  const int *data,
                                  int n,
                                  int stride,
                                  int threshold,
                                  int *selected,
                                  int max_selected,
                                  long long *reduction_out)
{
    if (!isprime || !data || n < 2 || stride <= 0 || max_selected < 0 ||
        (max_selected > 0 && !selected)) {
        if (reduction_out) {
            *reduction_out = 0;
        }
        return 0;
    }

    long long total = 0;
    int count = 0;

    for (int i = 2; i <= n; ++i) {
        int v = data[i * stride];

        if (isprime[i]) {
            if (v > threshold) {
                if (count < max_selected) {
                    selected[count] = i;
                    ++count;
                }
                total += (long long)(v - threshold) * i;
            } else {
                total -= (long long)(threshold - v);
            }
        } else if ((i & 3) == 0) {
            total += v / 2;
        }
    }

    if (reduction_out) {
        *reduction_out = total;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gather_prime_weighted_updates(const unsigned char *isprime, const int *data, int n, int stride, int threshold, int *selected, int max_selected, long long *reduction_out)
{
    if (!isprime || !data || n < 2 || stride <= 0 || max_selected < 0 ||
        (max_selected > 0 && !selected)) {
        if (reduction_out) {
            *reduction_out = 0;
        }
        return 0;
    }

    long long total = 0;
    int count = 0;

    if (max_selected > 0) {
        for (int idx = 2; idx <= n && count < max_selected; ++idx) {
            const int v = data[(long long)idx * stride];
            if (isprime[idx] && v > threshold) {
                selected[count++] = idx;
            }
        }
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e64m2((size_t)(n - 1));
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 2;
    while (i <= n) {
        const size_t remaining = (size_t)(n - i + 1);
        const size_t vl = __riscv_vsetvl_e64m2(remaining);

        const int *base = data + (long long)i * stride;
        (void)__riscv_vsetvl_e32m1(vl);
        const vint32m1_t vv = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);
        const vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vv, threshold, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (unsigned int)i, vl);
        const vuint32m1_t imod = __riscv_vand_vx_u32m1(vidx_u, 3u, vl);
        const vbool32_t m_div4 = __riscv_vmseq_vx_u32m1_b32(imod, 0u, vl);

        (void)__riscv_vsetvl_e8mf4(vl);
        const vuint8mf4_t vp8 = __riscv_vle8_v_u8mf4(isprime + i, vl);
        (void)__riscv_vsetvl_e32m1(vl);
        const vuint32m1_t vp32 = __riscv_vzext_vf4_u32m1(vp8, vl);
        const vbool32_t m_prime = __riscv_vmsne_vx_u32m1_b32(vp32, 0u, vl);

        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, threshold, vl);
        const vbool32_t m_prime_gt = __riscv_vmand_mm_b32(m_prime, m_gt, vl);
        const vbool32_t m_prime_le =
            __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_gt, vl), vl);
        const vbool32_t m_nonprime_div4 =
            __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_prime, vl), m_div4, vl);

        vint32m1_t vq = __riscv_vsra_vx_i32m1(vv, 1, vl);
        const vint32m1_t vodd = __riscv_vand_vx_i32m1(vv, 1, vl);
        const vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
        const vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
        const vbool32_t m_negodd = __riscv_vmand_mm_b32(m_neg, m_odd, vl);
        vq = __riscv_vadd_vx_i32m1_m(m_negodd, vq, 1, vl);

        const vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
        const vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vdiff, vidx, vl);
        const vint64m2_t vdiff64 = __riscv_vsext_vf2_i64m2(vdiff, vl);
        const vint64m2_t vq64 = __riscv_vsext_vf2_i64m2(vq, vl);

        (void)__riscv_vsetvl_e64m2(vl);
        vacc = __riscv_vadd_vv_i64m2_m(m_prime_gt, vacc, vprod, vl);
        vacc = __riscv_vadd_vv_i64m2_m(m_prime_le, vacc, vdiff64, vl);
        vacc = __riscv_vadd_vv_i64m2_m(m_nonprime_div4, vacc, vq64, vl);

        i += (int)vl;
    }

    const size_t vlred = __riscv_vsetvl_e64m2((size_t)(n - 1));
    const vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, vlred);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, v0, vlred);
    int64_t tmp_sum = 0;
    __riscv_vse64_v_i64m1(&tmp_sum, vred, 1);
    total = (long long)tmp_sum;

    if (reduction_out) {
        *reduction_out = total;
    }

    return count;
}
