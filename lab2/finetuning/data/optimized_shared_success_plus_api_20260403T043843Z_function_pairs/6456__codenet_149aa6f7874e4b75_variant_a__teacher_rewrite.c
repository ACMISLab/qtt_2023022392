/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6456
 * Dataset record id: teacher::codenet_149aa6f7874e4b75_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_149aa6f7874e4b75_variant_a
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
int mark_stride_candidates(const int *data, int n, int stride, int threshold, int *active, long long *sum_active)
{
    if (data == 0 || active == 0 || sum_active == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        int v = data[i * stride];
        active[i] = (v >= threshold) ? 1 : 0;
    }

    for (int step = 2; step <= n / step; ++step) {
        if (active[step - 1] == 0) {
            continue;
        }

        for (int j = step * step; j <= n; j += step) {
            int idx = j - 1;
            int cur = data[idx * stride];
            int prev = data[(idx - step) * stride];

            if (cur <= prev || cur - prev < threshold / 4 || (cur % step) == 0) {
                active[idx] = 0;
            }
        }
    }

    long long total = 0;
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (active[i] != 0) {
            total += (long long)data[i * stride];
            ++kept;
        }
    }

    *sum_active = total;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_stride_candidates(const int *data, int n, int stride, int threshold, int *active, long long *sum_active)
{
    if (data == 0 || active == 0 || sum_active == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    const int32_t *data32 = (const int32_t *)data;
    int32_t *active32 = (int32_t *)active;
    ptrdiff_t data_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);

        if (threshold == (-2147483647 - 1)) {
            __riscv_vse32_v_i32m1(active32 + i, ones, vl);
        } else {
            vint32m1_t vs =
                __riscv_vlse32_v_i32m1(data32 + (ptrdiff_t)i * (ptrdiff_t)stride, data_byte_stride, vl);
            vbool32_t mask = __riscv_vmsgt_vx_i32m1_b32(vs, threshold - 1, vl);
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t merged = __riscv_vmerge_vxm_i32m1(zeros, 1, mask, vl);
            __riscv_vse32_v_i32m1(active32 + i, merged, vl);
        }

        i += (int)vl;
    }

    for (int step = 2; step <= n / step; ++step) {
        if (active[step - 1] == 0) {
            continue;
        }

        for (int j = step * step; j <= n; j += step) {
            int idx = j - 1;
            int cur = data[idx * stride];
            int prev = data[(idx - step) * stride];

            if (cur <= prev || cur - prev < threshold / 4 || (cur % step) == 0) {
                active[idx] = 0;
            }
        }
    }

    long long total = 0;
    int kept = 0;

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t sum_acc = __riscv_vmv_v_x_i64m2(0, vl);
    vint64m2_t cnt_acc = __riscv_vmv_v_x_i64m2(0, vl);

    int i = 0;
    for (; i + (int)vl <= n; i += (int)vl) {
        vint32m1_t vact = __riscv_vle32_v_i32m1(active32 + i, vl);
        vint32m1_t vdat =
            __riscv_vlse32_v_i32m1(data32 + (ptrdiff_t)i * (ptrdiff_t)stride, data_byte_stride, vl);

        vint64m2_t vact64 = __riscv_vsext_vf2_i64m2(vact, vl);
        vint64m2_t vdat64 = __riscv_vsext_vf2_i64m2(vdat, vl);
        sum_acc = __riscv_vadd_vv_i64m2(sum_acc, __riscv_vmul_vv_i64m2(vdat64, vact64, vl), vl);
        cnt_acc = __riscv_vadd_vv_i64m2(cnt_acc, vact64, vl);
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vsum1 = __riscv_vredsum_vs_i64m2_i64m1(sum_acc, vzero1, vl);
    vint64m1_t vcnt1 = __riscv_vredsum_vs_i64m2_i64m1(cnt_acc, vzero1, vl);
    total = (long long)__riscv_vmv_x_s_i64m1_i64(vsum1);
    kept = (int)__riscv_vmv_x_s_i64m1_i64(vcnt1);

    for (; i < n; ++i) {
        if (active[i] != 0) {
            total += (long long)data[(ptrdiff_t)i * (ptrdiff_t)stride];
            ++kept;
        }
    }

    *sum_active = total;
    return kept;
}
