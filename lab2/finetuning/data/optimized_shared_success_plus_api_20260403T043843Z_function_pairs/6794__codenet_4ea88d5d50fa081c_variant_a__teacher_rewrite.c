/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6794
 * Dataset record id: teacher::codenet_4ea88d5d50fa081c_variant_a::grounded_direct_v1
 * sample_id: codenet_4ea88d5d50fa081c_variant_a
 * split: val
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
int select_balanced_segment(const int *x, int n, int tolerance, int *out_l, int *out_r, long long *out_sum) {
    if (x == 0 || n <= 0) {
        if (out_l) *out_l = -1;
        if (out_r) *out_r = -1;
        if (out_sum) *out_sum = 0;
        return 0;
    }

    int best_l = 0;
    int best_r = 0;
    int best_len = 1;
    long long best_acc = x[0];

    for (int c = 0; c < n; ++c) {
        int radius = 0;
        long long acc = *(x + c);

        while (c - radius - 1 >= 0 && c + radius + 1 < n) {
            int lv = *(x + c - radius - 1);
            int rv = *(x + c + radius + 1);
            int diff = lv - rv;
            if (diff < 0) diff = -diff;
            if (diff > tolerance) break;
            acc += (long long)lv + (long long)rv;
            ++radius;
        }

        int l = c - radius;
        int r = c + radius;
        int len = r - l + 1;
        if (len > best_len || (len == best_len && acc > best_acc)) {
            best_l = l;
            best_r = r;
            best_len = len;
            best_acc = acc;
        }
    }

    for (int c = 0; c < n - 1; ++c) {
        int radius = 0;
        long long acc = 0;

        while (c - radius >= 0 && c + radius + 1 < n) {
            int lv = *(x + c - radius);
            int rv = *(x + c + radius + 1);
            int diff = lv - rv;
            if (diff < 0) diff = -diff;
            if (diff > tolerance) break;
            acc += (long long)lv + (long long)rv;
            ++radius;
        }

        if (radius > 0) {
            int l = c - radius + 1;
            int r = c + radius;
            int len = r - l + 1;
            if (len > best_len || (len == best_len && acc > best_acc)) {
                best_l = l;
                best_r = r;
                best_len = len;
                best_acc = acc;
            }
        }
    }

    if (out_l) *out_l = best_l;
    if (out_r) *out_r = best_r;
    if (out_sum) *out_sum = best_acc;
    return best_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_balanced_segment(const int *x, int n, int tolerance, int *out_l, int *out_r, long long *out_sum)
{
    if (x == 0 || n <= 0) {
        if (out_l) *out_l = -1;
        if (out_r) *out_r = -1;
        if (out_sum) *out_sum = 0;
        return 0;
    }

    const size_t vlmax64m2 = __riscv_vsetvlmax_e64m2();
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax64m2);

    int best_l = 0;
    int best_r = 0;
    int best_len = 1;
    long long best_acc = x[0];

    for (int c = 0; c < n; ++c) {
        int radius = 0;
        while (c - radius - 1 >= 0 && c + radius + 1 < n) {
            int lv = x[c - radius - 1];
            int rv = x[c + radius + 1];
            int diff = lv - rv;
            if (diff < 0) diff = -diff;
            if (diff > tolerance) break;
            ++radius;
        }

        int l = c - radius;
        int r = c + radius;
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64m2);
        int idx = l;
        while (idx <= r) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(r - idx + 1));
            vint32m1_t vx32 = __riscv_vle32_v_i32m1((const int32_t *)(x + idx), vl);
            vint64m2_t vx64 = __riscv_vsext_vf2_i64m2(vx32, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vx64, vl);
            idx += (int)vl;
        }
        vint64m1_t vs = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax64m2);
        long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vs);

        int len = r - l + 1;
        if (len > best_len || (len == best_len && acc > best_acc)) {
            best_l = l;
            best_r = r;
            best_len = len;
            best_acc = acc;
        }
    }

    for (int c = 0; c < n - 1; ++c) {
        int radius = 0;
        while (c - radius >= 0 && c + radius + 1 < n) {
            int lv = x[c - radius];
            int rv = x[c + radius + 1];
            int diff = lv - rv;
            if (diff < 0) diff = -diff;
            if (diff > tolerance) break;
            ++radius;
        }

        if (radius > 0) {
            int l = c - radius + 1;
            int r = c + radius;
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64m2);
            int idx = l;
            while (idx <= r) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(r - idx + 1));
                vint32m1_t vx32 = __riscv_vle32_v_i32m1((const int32_t *)(x + idx), vl);
                vint64m2_t vx64 = __riscv_vsext_vf2_i64m2(vx32, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, vx64, vl);
                idx += (int)vl;
            }
            vint64m1_t vs = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax64m2);
            long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vs);

            int len = r - l + 1;
            if (len > best_len || (len == best_len && acc > best_acc)) {
                best_l = l;
                best_r = r;
                best_len = len;
                best_acc = acc;
            }
        }
    }

    if (out_l) *out_l = best_l;
    if (out_r) *out_r = best_r;
    if (out_sum) *out_sum = best_acc;
    return best_len;
}
