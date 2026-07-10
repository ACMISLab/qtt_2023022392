/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1150
 * Dataset record id: teacher::codenet_28bed4456e70d555_variant_a::grounded_direct_v1
 * sample_id: codenet_28bed4456e70d555_variant_a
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
long long strided_topk_conditional_reduce(const int *src, int n, int stride, int k, int *topk) {
    if (!src || !topk || n <= 0 || stride <= 0 || k <= 0) {
        return 0;
    }

    int filled = 0;
    long long discarded_sum = 0;

    for (int idx = 0; idx < n; idx += stride) {
        const int *p = src + idx;
        int v = *p;

        if (filled < k) {
            int pos = filled;
            while (pos > 0 && topk[pos - 1] < v) {
                topk[pos] = topk[pos - 1];
                pos--;
            }
            topk[pos] = v;
            filled++;
        } else if (v > topk[k - 1]) {
            discarded_sum += topk[k - 1];
            int pos = k - 1;
            while (pos > 0 && topk[pos - 1] < v) {
                topk[pos] = topk[pos - 1];
                pos--;
            }
            topk[pos] = v;
        } else {
            discarded_sum += v;
        }
    }

    long long score = 0;
    for (int i = 0; i < filled; ++i) {
        if ((i & 1) == 0) {
            score += topk[i];
        } else {
            score += (long long)topk[i] * (i + 1);
        }
    }

    return score - discarded_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_topk_conditional_reduce(const int *src, int n, int stride, int k, int *topk)
{
    if (!src || !topk || n <= 0 || stride <= 0 || k <= 0) {
        return 0;
    }

    int filled = 0;
    int total = (n - 1) / stride + 1;
    long stride_bytes = (long)stride * (long)sizeof(int);

    long long discarded_scalar = 0;
    int processed = 0;

    while (processed < total && filled < k) {
        int v = src[(long)processed * (long)stride];
        int pos = filled;
        while (pos > 0 && topk[pos - 1] < v) {
            topk[pos] = topk[pos - 1];
            pos--;
        }
        topk[pos] = v;
        filled++;
        processed++;
    }

    size_t vlmax64 = __riscv_vsetvlmax_e64m2();
    vint64m2_t vdiscard = __riscv_vmv_v_x_i64m2(0, vlmax64);

    while (processed < total) {
        int threshold = topk[k - 1];
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - processed));
        const int *base = src + (long)processed * (long)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);

        vbool32_t mkeep = __riscv_vmsgt_vx_i32m1_b32(vv, threshold, vl);
        vbool32_t mdisc = __riscv_vmsle_vx_i32m1_b32(vv, threshold, vl);

        vint64m2_t vaddend = __riscv_vsext_vf2_i64m2(vv, vl);
        vdiscard = __riscv_vadd_vv_i64m2_m(mdisc, vdiscard, vaddend, vl);

        size_t nkeep = __riscv_vcpop_m_b32(mkeep, vl);
        if (nkeep) {
            vint32m1_t vkeep = __riscv_vcompress_vm_i32m1(vv, mkeep, vl);
            int32_t keep_buf[vl];
            __riscv_vse32_v_i32m1(keep_buf, vkeep, vl);

            for (size_t t = 0; t < nkeep; ++t) {
                int v = (int)keep_buf[t];
                if (v > topk[k - 1]) {
                    discarded_scalar += topk[k - 1];
                    int pos = k - 1;
                    while (pos > 0 && topk[pos - 1] < v) {
                        topk[pos] = topk[pos - 1];
                        pos--;
                    }
                    topk[pos] = v;
                } else {
                    discarded_scalar += v;
                }
            }
        }

        processed += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e64m2(vlmax64);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vdiscard, vzero, vl);
    discarded_scalar += (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    long long score = 0;
    int i = 0;
    for (; i + 1 < filled; i += 2) {
        score += topk[i];
        score += (long long)topk[i + 1] * (long long)(i + 2);
    }
    if (i < filled) {
        score += topk[i];
    }

    return score - discarded_scalar;
}
