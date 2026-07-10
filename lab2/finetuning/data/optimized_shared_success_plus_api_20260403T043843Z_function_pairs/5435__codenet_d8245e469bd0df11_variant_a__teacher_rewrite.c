/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5435
 * Dataset record id: teacher::codenet_d8245e469bd0df11_variant_a::grounded_direct_v1
 * sample_id: codenet_d8245e469bd0df11_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
long long segment_tree_range_min_scalar(const long long *seg, int seg_len, int left, int right) {
    int l = left + seg_len;
    int r = right + seg_len + 1;
    long long ans = 9223372036854775807LL;
    while (l < r) {
        if (l & 1) {
            long long v = *(seg + l);
            ans = v < ans ? v : ans;
            l++;
        }
        if (r & 1) {
            r--;
            long long v = *(seg + r);
            ans = v < ans ? v : ans;
        }
        l >>= 1;
        r >>= 1;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long segment_tree_range_min_scalar(const long long *seg, int seg_len, int left, int right)
{
    int l = left + seg_len;
    int r = right + seg_len + 1;
    long long ans = LLONG_MAX;
    int64_t picked[128];
    int picked_count = 0;

    while (l < r) {
        if (l & 1) {
            if (picked_count < 128) {
                picked[picked_count++] = (int64_t)seg[l];
            } else {
                long long v = seg[l];
                ans = v < ans ? v : ans;
            }
            l++;
        }
        if (r & 1) {
            r--;
            if (picked_count < 128) {
                picked[picked_count++] = (int64_t)seg[r];
            } else {
                long long v = seg[r];
                ans = v < ans ? v : ans;
            }
        }
        l >>= 1;
        r >>= 1;
    }

    if (picked_count > 0) {
        size_t vlmax = __riscv_vsetvlmax_e64m1();
        vint64m1_t vmin = __riscv_vmv_v_x_i64m1((int64_t)LLONG_MAX, vlmax);

        for (int i = 0; i < picked_count; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(picked_count - i));
            vint64m1_t v = __riscv_vle64_v_i64m1(picked + i, vl);
            vmin = __riscv_vmin_vv_i64m1(vmin, v, vl);
            i += (int)vl;
        }

        vint64m1_t vinit = __riscv_vmv_v_x_i64m1((int64_t)LLONG_MAX, vlmax);
        vint64m1_t red = __riscv_vredmin_vs_i64m1_i64m1(vmin, vinit, vlmax);
        long long vec_min = (long long)__riscv_vmv_x_s_i64m1_i64(red);
        ans = vec_min < ans ? vec_min : ans;
    }

    return ans;
}
