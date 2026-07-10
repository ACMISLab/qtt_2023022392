/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2100
 * Dataset record id: teacher::codenet_4ba2b468d27864a2_variant_a::grounded_direct_v1
 * sample_id: codenet_4ba2b468d27864a2_variant_a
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
int compute_best_strided_segment(const int *src, int n, int stride, int gate) {
    if (src == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int reduced[n];
    for (int i = 0; i < n; ++i) {
        int v = src[i * stride];
        if (v < gate) {
            v += (gate - v) / 2;
        } else if ((i % 5) == 0) {
            v -= v / 6;
        }
        reduced[i] = v;
    }

    int prefix[n + 1];
    prefix[0] = 0;
    for (int i = 0; i < n; ++i) {
        prefix[i + 1] = prefix[i] + reduced[i];
    }

    int best = reduced[0];
    for (int left = 0; left < n; ++left) {
        int negative_penalty = 0;
        for (int right = left; right < n; ++right) {
            if (reduced[right] < 0) {
                negative_penalty += 1;
            }
            int sum = prefix[right + 1] - prefix[left];
            if (negative_penalty > 2) {
                sum -= negative_penalty;
            }
            if (sum > best) {
                best = sum;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_best_strided_segment(const int *src, int n, int stride, int gate)
{
    if (src == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int reduced[n];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *base = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, gate, vl);
        vint32m1_t vdiff = __riscv_vrsub_vx_i32m1(v, gate, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdiff, 1, vl);
        vint32m1_t v_lt = __riscv_vadd_vv_i32m1(v, vhalf, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t rem5 = __riscv_vremu_vx_u32m1(vidx, 5u, vl);
        vbool32_t m_mod0 = __riscv_vmseq_vx_u32m1_b32(rem5, 0u, vl);
        vbool32_t m_ge = __riscv_vmnot_m_b32(m_lt, vl);
        vbool32_t m_mod = __riscv_vmand_mm_b32(m_ge, m_mod0, vl);

        vint32m1_t vdiv6 = __riscv_vdiv_vx_i32m1(v, 6, vl);
        vint32m1_t v_mod = __riscv_vsub_vv_i32m1(v, vdiv6, vl);

        vint32m1_t vout = v;
        vout = __riscv_vmerge_vvm_i32m1(vout, v_lt, m_lt, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, v_mod, m_mod, vl);

        __riscv_vse32_v_i32m1((int32_t *)(reduced + i), vout, vl);
        i += (int)vl;
    }

    int best = reduced[0];
    int minS[n + 1];
    int minSN_prefix[n + 1];
    for (int t = 0; t <= n; ++t) {
        minS[t] = 2147483647;
        minSN_prefix[t] = 2147483647;
    }
    minS[0] = 0;
    minSN_prefix[0] = 0;

    int sum = 0;
    int neg = 0;
    for (int i = 1; i <= n; ++i) {
        int x = reduced[i - 1];
        sum += x;
        if (x < 0) {
            neg++;
        }

        int min_prefix = minS[neg];
        if (neg >= 1 && minS[neg - 1] < min_prefix) {
            min_prefix = minS[neg - 1];
        }
        if (neg >= 2 && minS[neg - 2] < min_prefix) {
            min_prefix = minS[neg - 2];
        }

        int candA = sum - min_prefix;
        if (candA > best) {
            best = candA;
        }

        if (neg >= 3) {
            int candB = (sum - neg) - minSN_prefix[neg - 3];
            if (candB > best) {
                best = candB;
            }
        }

        if (sum < minS[neg]) {
            minS[neg] = sum;
        }

        int valSN = sum - neg;
        if (neg > 0 && minSN_prefix[neg - 1] < minSN_prefix[neg]) {
            minSN_prefix[neg] = minSN_prefix[neg - 1];
        }
        if (valSN < minSN_prefix[neg]) {
            minSN_prefix[neg] = valSN;
        }
    }

    return best;
}
