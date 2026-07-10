/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2055
 * Dataset record id: teacher::codenet_49e2e18883cff5d9_variant_a::grounded_direct_v1
 * sample_id: codenet_49e2e18883cff5d9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int count_strided_near_matches(const int *text, int n, const int *pattern, int m, int base, int mod, int stride) {
    if (!text || !pattern || n <= 0 || m <= 0 || n < m) return 0;
    if (base <= 1) base = 257;
    if (mod <= base) mod = 1000003;
    if (stride <= 0) stride = 1;

    long long h = 1;
    for (int i = 1; i < m; ++i) {
        h = (h * base) % mod;
    }

    long long pat_hash = 0;
    long long win_hash = 0;
    for (int i = 0; i < m; ++i) {
        long long pv = pattern[i] % mod;
        long long tv = text[i] % mod;
        if (pv < 0) pv += mod;
        if (tv < 0) tv += mod;
        pat_hash = (pat_hash * base + pv) % mod;
        win_hash = (win_hash * base + tv) % mod;
    }

    int score = 0;
    for (int start = 0; start <= n - m; ++start) {
        if (pat_hash == win_hash) {
            int mismatch = 0;
            for (int j = 0; j < m; ++j) {
                int tv = text[start + j];
                int pv = pattern[j];
                if (tv != pv) {
                    ++mismatch;
                    if ((j % stride) == 0) {
                        int diff = tv - pv;
                        if (diff < 0) diff = -diff;
                        if (diff > 3) ++mismatch;
                    }
                    if (mismatch > 3) break;
                }
            }
            if (mismatch <= 3) {
                score += (mismatch == 0) ? 3 : 1;
            }
        }

        if (start < n - m) {
            long long out = text[start] % mod;
            long long in = text[start + m] % mod;
            if (out < 0) out += mod;
            if (in < 0) in += mod;

            long long removed = (out * h) % mod;
            long long shifted = win_hash - removed;
            if (shifted < 0) shifted += mod;
            win_hash = (shifted * base + in) % mod;
        }
    }

    long long stride_sum = 0;
    for (int i = 0; i < n; i += stride) {
        int v = text[i];
        if (v >= 0) {
            stride_sum += v;
        } else if (((i / stride) & 1) == 0) {
            stride_sum -= v;
        } else {
            stride_sum += (-v) / 2;
        }
    }

    score += (int)(stride_sum % 13);
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_near_matches(const int *text, int n, const int *pattern, int m, int base, int mod, int stride)
{
    if (!text || !pattern || n <= 0 || m <= 0 || n < m) return 0;
    if (base <= 1) base = 257;
    if (mod <= base) mod = 1000003;
    if (stride <= 0) stride = 1;

    long long h = 1;
    for (int i = 1; i < m; ++i) {
        h = (h * base) % mod;
    }

    long long pat_hash = 0;
    long long win_hash = 0;
    for (int i = 0; i < m; ++i) {
        long long pv = pattern[i] % mod;
        long long tv = text[i] % mod;
        if (pv < 0) pv += mod;
        if (tv < 0) tv += mod;
        pat_hash = (pat_hash * base + pv) % mod;
        win_hash = (win_hash * base + tv) % mod;
    }

    int score = 0;
    for (int start = 0; start <= n - m; ++start) {
        if (pat_hash == win_hash) {
            int mismatch = 0;
            for (int j = 0; j < m; ++j) {
                int tv = text[start + j];
                int pv = pattern[j];
                if (tv != pv) {
                    ++mismatch;
                    if ((j % stride) == 0) {
                        int diff = tv - pv;
                        if (diff < 0) diff = -diff;
                        if (diff > 3) ++mismatch;
                    }
                    if (mismatch > 3) break;
                }
            }
            if (mismatch <= 3) {
                score += (mismatch == 0) ? 3 : 1;
            }
        }

        if (start < n - m) {
            long long out = text[start] % mod;
            long long in = text[start + m] % mod;
            if (out < 0) out += mod;
            if (in < 0) in += mod;

            long long removed = (out * h) % mod;
            long long shifted = win_hash - removed;
            if (shifted < 0) shifted += mod;
            win_hash = (shifted * base + in) % mod;
        }
    }

    long long stride_sum = 0;
    {
        long long count_ll = ((long long)n + (long long)stride - 1LL) / (long long)stride;
        int count = (int)count_ll;

        if (count > 0) {
            const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int k = 0; k < count; k += (int)vlmax) {
                size_t rem = (size_t)(count - k);
                vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

                const int32_t *base = (const int32_t *)(text + (ptrdiff_t)k * (ptrdiff_t)stride);
                vint32m1_t v = __riscv_vlse32_v_i32m1_m(m_active, base, byte_stride, vlmax);

                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);

                vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vlmax);
                vuint32m1_t parity = __riscv_vand_vx_u32m1(idx, 1u, vlmax);
                vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(parity, 0u, vlmax);

                vint32m1_t abs = __riscv_vneg_v_i32m1(v, vlmax);
                vint32m1_t half = __riscv_vsra_vx_i32m1(abs, 1, vlmax);
                vint32m1_t neg_contrib = __riscv_vmerge_vvm_i32m1(abs, half, m_odd, vlmax);
                vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(v, neg_contrib, m_neg, vlmax);

                vbool32_t m_inactive = __riscv_vmnot_m_b32(m_active, vlmax);
                contrib = __riscv_vmerge_vxm_i32m1(contrib, 0, m_inactive, vlmax);

                vint64m2_t contrib64 = __riscv_vsext_vf2_i64m2(contrib, vlmax);
                vacc = __riscv_vadd_vv_i64m2(vacc, contrib64, vlmax);
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
            stride_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
        }
    }

    score += (int)(stride_sum % 13);
    return score;
}
