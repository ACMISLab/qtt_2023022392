/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3116
 * Dataset record id: teacher::codenet_7591018000b9bfc5_variant_a::grounded_direct_v1
 * sample_id: codenet_7591018000b9bfc5_variant_a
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
int build_stride_histogram_score(const int *input, int n, int stride, int limit,
                                 int *anchors, int max_anchors, int *seen, long long *hist)
{
    if (!input || !anchors || !seen || !hist || n <= 0 || stride <= 0 || limit <= 1 || max_anchors <= 0) {
        return 0;
    }

    for (int i = 0; i < limit; ++i) {
        seen[i] = 0;
        hist[i] = 0;
    }

    int anchor_count = 0;
    int score = 0;

    for (int idx = 0; idx < n; idx += stride) {
        long long raw = *(input + idx);
        if (raw < 0) {
            raw = -raw;
        }
        if (raw == 0) {
            continue;
        }

        int x = (int)(raw % limit);
        if (x == 0) {
            x = limit - 1;
        }

        if (seen[x] == 0) {
            seen[x] = 1;
            if (anchor_count < max_anchors) {
                anchors[anchor_count++] = x;
            }
        }

        for (int j = 0; j < anchor_count; ++j) {
            int a = anchors[j];
            int pos = (int)(((long long)x * (long long)a + idx) % limit);

            if ((((idx / stride) + j) & 1) != 0) {
                hist[pos] += a;
            } else {
                hist[pos] -= x;
            }

            if (x % a == 0) {
                break;
            }
        }

        long long window_sum = 0;
        for (int k = idx; k >= 0 && k > idx - 3 * stride; k -= stride) {
            window_sum += *(input + k);
        }

        if ((window_sum & 1LL) == 0) {
            score += (int)(window_sum % 101);
        } else {
            score -= (int)(window_sum % 103);
        }
    }

    for (int i = 0; i < limit; ++i) {
        if (hist[i] > 0) {
            score += (int)(hist[i] % 17);
        } else if (hist[i] < 0) {
            score -= (int)((-hist[i]) % 19);
        }
    }

    return score + anchor_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_histogram_score(const int *input, int n, int stride, int limit, int *anchors, int max_anchors, int *seen, long long *hist)
{
    if (!input || !anchors || !seen || !hist || n <= 0 || stride <= 0 || limit <= 1 || max_anchors <= 0) {
        return 0;
    }

    for (int i = 0; i < limit; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(seen + i), vz, vl);
        i += (int)vl;
    }
    for (int i = 0; i < limit; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - i));
        vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(hist + i), vz, vl);
        i += (int)vl;
    }

    int anchor_count = 0;
    int score = 0;
    for (int step = 0, idx = 0; idx < n; idx += stride, ++step) {
        long long raw = (long long)input[idx];
        if (raw < 0) {
            raw = -raw;
        }
        if (raw == 0) {
            continue;
        }

        int x = (int)(raw % (long long)limit);
        if (x == 0) {
            x = limit - 1;
        }

        if (seen[x] == 0) {
            seen[x] = 1;
            if (anchor_count < max_anchors) {
                anchors[anchor_count++] = x;
            }
        }

        for (int j = 0; j < anchor_count; ++j) {
            int a = anchors[j];
            int pos = (int)(((long long)x * (long long)a + (long long)idx) % (long long)limit);

            if (((step + j) & 1) != 0) {
                hist[pos] += (long long)a;
            } else {
                hist[pos] -= (long long)x;
            }

            if (x % a == 0) {
                break;
            }
        }

        long long window_sum = 0;
        for (int k = idx; k >= 0 && k > idx - 3 * stride; k -= stride) {
            window_sum += (long long)input[k];
        }

        if ((window_sum & 1LL) == 0) {
            score += (int)(window_sum % 101LL);
        } else {
            score -= (int)(window_sum % 103LL);
        }
    }

    {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)limit);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);

        for (int i = 0; i < limit; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - i));
            vint64m1_t vh = __riscv_vle64_v_i64m1((const int64_t *)(hist + i), vl);

            vbool64_t mpos = __riscv_vmsgt_vx_i64m1_b64(vh, 0, vl);
            vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(vh, 0, vl);

            vint64m1_t vrem17 = __riscv_vrem_vx_i64m1(vh, 17, vl);
            vint64m1_t vneg = __riscv_vneg_v_i64m1(vh, vl);
            vint64m1_t vrem19 = __riscv_vrem_vx_i64m1(vneg, 19, vl);
            vint64m1_t vneg19 = __riscv_vneg_v_i64m1(vrem19, vl);

            vint64m1_t vcontrib = __riscv_vmerge_vvm_i64m1(vzero, vrem17, mpos, vl);
            vcontrib = __riscv_vmerge_vvm_i64m1(vcontrib, vneg19, mneg, vl);

            vacc = __riscv_vadd_vv_i64m1(vacc, vcontrib, vl);
            i += (int)vl;
        }

        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
        long long adj = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
        score += (int)adj;
    }

    return score + anchor_count;
}
