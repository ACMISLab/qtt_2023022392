/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2933
 * Dataset record id: teacher::codenet_6c732dc6306572f2_variant_a::grounded_direct_v1
 * sample_id: codenet_6c732dc6306572f2_variant_a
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
long long strided_suffix_gap_score(const int *v, int n, int t, int stride, long long *prefix, long long *gap, int work_len) {
    if (!v || !prefix || !gap || n <= 0 || t <= 0 || stride <= 0) {
        return 0;
    }
    if (t + n > work_len) {
        return 0;
    }

    prefix[t - 1] = 0;
    for (int i = 0; i < n; ++i) {
        int src = i * stride;
        prefix[i + t] = prefix[i + t - 1] + (long long)v[src];
    }

    long long best = -(1LL << 60);
    for (int i = n; i >= 0; --i) {
        int idx = i + t - 1;
        if (prefix[idx] > best) {
            best = prefix[idx];
        }
        gap[idx] = best - prefix[idx];
    }

    long long score = 0;
    for (int i = 0; i < n; ++i) {
        int idx = i + t;
        long long g = gap[idx - 1];
        if ((i & 1) == 0) {
            score += g;
        } else if (g > score) {
            score = g;
        }
        if (i >= stride && prefix[idx] < prefix[idx - stride]) {
            score += prefix[idx - stride] - prefix[idx];
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_suffix_gap_score(const int *v, int n, int t, int stride, long long *prefix, long long *gap, int work_len)
{
    if (!v || !prefix || !gap || n <= 0 || t <= 0 || stride <= 0) {
        return 0;
    }
    if (t + n > work_len) {
        return 0;
    }

    prefix[t - 1] = 0;
    {
        int i = 0;
        long long run = 0;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vv = __riscv_vlse32_v_i32m1((const int32_t *)(v + (ptrdiff_t)i * stride), byte_stride, vl);
            vint64m2_t vs = __riscv_vwcvt_x_x_v_i64m2(vv, vl);

            for (size_t off = 1; off < vl; off <<= 1) {
                vint64m2_t vsh = __riscv_vslideup_vx_i64m2(__riscv_vmv_v_x_i64m2(0, vl), vs, off, vl);
                vs = __riscv_vadd_vv_i64m2(vs, vsh, vl);
            }

            vint64m2_t vout = __riscv_vadd_vx_i64m2(vs, (int64_t)run, vl);
            __riscv_vse64_v_i64m2((int64_t *)(prefix + i + t), vout, vl);

            vint64m2_t vlast = __riscv_vslidedown_vx_i64m2(vout, vl - 1, vl);
            __riscv_vse64_v_i64m2((int64_t *)&run, vlast, 1);
            i += (int)vl;
        }
    }

    long long best = -(1LL << 60);
    for (int i = n; i >= 0; --i) {
        int idx = i + t - 1;
        if (prefix[idx] > best) {
            best = prefix[idx];
        }
        gap[idx] = best - prefix[idx];
    }

    long long score = 0;
    for (int i = 0; i < n; ++i) {
        int idx = i + t;
        long long g = gap[idx - 1];
        if ((i & 1) == 0) {
            score += g;
        } else if (g > score) {
            score = g;
        }
        if (i >= stride && prefix[idx] < prefix[idx - stride]) {
            score += prefix[idx - stride] - prefix[idx];
        }
    }

    return score;
}
