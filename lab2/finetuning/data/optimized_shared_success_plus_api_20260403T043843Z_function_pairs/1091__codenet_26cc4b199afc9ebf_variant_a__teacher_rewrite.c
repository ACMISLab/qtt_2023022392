/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1091
 * Dataset record id: teacher::codenet_26cc4b199afc9ebf_variant_a::grounded_direct_v1
 * sample_id: codenet_26cc4b199afc9ebf_variant_a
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
long long stride_filtered_reduction(const int *data, int n, const int *periods, int period_count, int stride, int *mask) {
    if (!data || !mask || n <= 0 || stride <= 0) {
        return 0;
    }
    if (period_count > 0 && !periods) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    for (int k = 0; k < period_count; ++k) {
        int p = periods[k];
        if (p < 2) {
            continue;
        }
        for (int j = p - 1; j < n; j += p) {
            mask[j] = 0;
        }
    }

    for (int i = 1; i + 1 < n; ++i) {
        if (mask[i] == 0) {
            int left = *(data + i - 1);
            int cur = *(data + i);
            int right = *(data + i + 1);
            if (cur > left && cur > right) {
                mask[i] = 1;
            }
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; i += stride) {
        int v = data[i];
        if (mask[i]) {
            sum += (long long)v;
        } else if (v > 0) {
            sum -= (long long)(v / 2);
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_filtered_reduction(const int *data, int n, const int *periods, int period_count, int stride, int *mask)
{
    if (!data || !mask || n <= 0 || stride <= 0) {
        return 0;
    }
    if (period_count > 0 && !periods) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    for (int k = 0; k < period_count; ++k) {
        int p = periods[k];
        if (p < 2) {
            continue;
        }
        for (int j = p - 1; j < n; j += p) {
            mask[j] = 0;
        }
    }

    for (int i = 1; i + 1 < n; ++i) {
        if (mask[i] == 0) {
            int left = data[i - 1];
            int cur = data[i];
            int right = data[i + 1];
            if (cur > left && cur > right) {
                mask[i] = 1;
            }
        }
    }

    long long sum = 0;
    size_t count = (size_t)((n + stride - 1) / stride);
    size_t vl = __riscv_vsetvl_e32m1(count);
    ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

    size_t idx = 0;
    while (idx + vl <= count) {
        const int32_t *dptr = (const int32_t *)(data + (idx * (size_t)stride));
        const int32_t *mptr = (const int32_t *)(mask + (idx * (size_t)stride));

        vint32m1_t v = __riscv_vlse32_v_i32m1(dptr, stride_bytes, vl);
        vint32m1_t vm = __riscv_vlse32_v_i32m1(mptr, stride_bytes, vl);

        vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(vm, 0, vl);
        vbool32_t pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vbool32_t sub = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(keep, vl), pos, vl);

        vint32m1_t half = __riscv_vsra_vx_i32m1(v, 1, vl);
        vint32m1_t neg_half = __riscv_vneg_v_i32m1(half, vl);

        vint32m1_t contrib = __riscv_vmv_v_x_i32m1(0, vl);
        contrib = __riscv_vmerge_vvm_i32m1(contrib, neg_half, sub, vl);
        contrib = __riscv_vmerge_vvm_i32m1(contrib, v, keep, vl);

        vint64m2_t contrib64 = __riscv_vsext_vf2_i64m2(contrib, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, contrib64, vl);

        idx += vl;
    }

    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, vl), vl);
    sum = (long long)__riscv_vmv_x_s_i64m1_i64(red);

    for (; idx < count; ++idx) {
        int i = (int)(idx * (size_t)stride);
        int v = data[i];
        if (mask[i]) {
            sum += (long long)v;
        } else if (v > 0) {
            sum -= (long long)(v / 2);
        }
    }

    return sum;
}
