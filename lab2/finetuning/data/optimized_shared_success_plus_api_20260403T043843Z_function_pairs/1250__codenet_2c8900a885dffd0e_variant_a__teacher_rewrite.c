/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1250
 * Dataset record id: teacher::codenet_2c8900a885dffd0e_variant_a::grounded_direct_v1
 * sample_id: codenet_2c8900a885dffd0e_variant_a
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
int mirror_stride_conditional_sum(const int *data, int length, int stride, int ignore_below, int tolerance, long long *result)
{
    if (data == 0 || result == 0 || length <= 0 || stride <= 0 || tolerance < 0) {
        return -1;
    }

    int left = 0;
    int right = length - 1;
    long long acc = 0;
    int matched_pairs = 0;

    while (left <= right) {
        int lv = *(data + left * stride);
        int rv = *(data + right * stride);

        if (lv < ignore_below) {
            left++;
            continue;
        }
        if (rv < ignore_below) {
            right--;
            continue;
        }

        if (left == right) {
            acc += lv;
            matched_pairs++;
            break;
        }

        int diff = lv - rv;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff <= tolerance) {
            acc += (long long)lv + (long long)rv;
            matched_pairs++;
        } else {
            acc -= diff;
        }

        left++;
        right--;
    }

    *result = acc;
    return matched_pairs;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mirror_stride_conditional_sum(const int *data, int length, int stride, int ignore_below, int tolerance, long long *result)
{
    if (data == 0 || result == 0 || length <= 0 || stride <= 0 || tolerance < 0) {
        return -1;
    }

    int64_t filtered[length];
    int valid_count = 0;

    for (int i = 0; i < length; ++i) {
        int v = *(data + (ptrdiff_t)i * (ptrdiff_t)stride);
        if (v >= ignore_below) {
            filtered[valid_count++] = (int64_t)v;
        }
    }

    long long acc = 0;
    int matched_pairs = 0;
    int left = 0;
    int right = valid_count - 1;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vcnt = __riscv_vmv_v_x_i64m1(0, vlmax);

    while (left < right) {
        size_t pair_count = (size_t)((right - left + 1) / 2);
        size_t vl = __riscv_vsetvl_e64m1(pair_count);

        const int64_t *left_base = filtered + left;
        const int64_t *right_base = filtered + right;

        vint64m1_t vleft = __riscv_vle64_v_i64m1(left_base, vl);
        vint64m1_t vright = __riscv_vlse64_v_i64m1(right_base, -(ptrdiff_t)sizeof(int64_t), vl);

        vint64m1_t vdiff = __riscv_vsub_vv_i64m1(vleft, vright, vl);
        vint64m1_t sign = __riscv_vsra_vx_i64m1(vdiff, 63, vl);
        vint64m1_t vdiff_abs = __riscv_vsub_vv_i64m1(__riscv_vxor_vv_i64m1(vdiff, sign, vl), sign, vl);
        vbool64_t match = __riscv_vmsle_vx_i64m1_b64(vdiff_abs, (long long)tolerance, vl);

        vint64m1_t vnegdiff = __riscv_vneg_v_i64m1(vdiff_abs, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, vnegdiff, vl);

        vint64m1_t vsum = __riscv_vadd_vv_i64m1(vleft, vright, vl);
        vint64m1_t vcorr = __riscv_vadd_vv_i64m1(vsum, vdiff_abs, vl);
        vacc = __riscv_vadd_vv_i64m1_m(match, vacc, vcorr, vl);

        vcnt = __riscv_vadd_vx_i64m1_m(match, vcnt, 1, vl);

        left += (int)vl;
        right -= (int)vl;
    }

    __riscv_vsetvl_e64m1(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vacc_sum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    vint64m1_t vcnt_sum = __riscv_vredsum_vs_i64m1_i64m1(vcnt, vzero, vlmax);
    acc = (long long)__riscv_vmv_x_s_i64m1_i64(vacc_sum);
    matched_pairs = (int)__riscv_vmv_x_s_i64m1_i64(vcnt_sum);

    if (left == right) {
        acc += (long long)(int)filtered[left];
        matched_pairs++;
    }

    *result = acc;
    return matched_pairs;
}
