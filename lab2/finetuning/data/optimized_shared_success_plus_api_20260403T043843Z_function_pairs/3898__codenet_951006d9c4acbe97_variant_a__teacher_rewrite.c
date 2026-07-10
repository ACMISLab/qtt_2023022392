/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3898
 * Dataset record id: teacher::codenet_951006d9c4acbe97_variant_a::grounded_direct_v1
 * sample_id: codenet_951006d9c4acbe97_variant_a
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
int interpolation_stride_score(const int *arr, int n, int key, int stride, long long *score)
{
    if (arr == 0 || score == 0 || n <= 0) return -1;
    if (stride <= 0) stride = 1;

    int low = 0;
    int high = n - 1;
    int found = -1;
    long long acc = 0;

    while (low <= high && key >= arr[low] && key <= arr[high]) {
        int denom = arr[high] - arr[low];
        int pos;
        if (denom == 0) {
            pos = low;
        } else {
            long long num = (long long)(key - arr[low]) * (high - low);
            pos = low + (int)(num / denom);
        }

        if (pos < low) pos = low;
        if (pos > high) pos = high;

        int left = pos - stride;
        int right = pos + stride;
        if (left < low) left = low;
        if (right > high) right = high;

        int i = left;
        while (i <= right) {
            long long diff = (long long)*(arr + i) - key;
            acc += diff >= 0 ? diff : -diff;
            i += stride;
        }

        if (arr[pos] == key) {
            found = pos;
            break;
        }
        if (arr[pos] < key) {
            low = pos + 1;
        } else {
            high = pos - 1;
        }

        if (high - low < stride) {
            int j = low;
            while (j <= high) {
                long long diff = (long long)arr[j] - key;
                acc += diff >= 0 ? diff : -diff;
                if (arr[j] == key) found = j;
                j++;
            }
            break;
        }
    }

    if (found < 0) {
        int k = 0;
        while (k < n) {
            long long diff = (long long)arr[k] - key;
            if ((k % stride) == 0 || arr[k] == key) {
                acc += diff >= 0 ? diff : -diff;
            }
            if (arr[k] == key) {
                found = k;
                break;
            }
            k++;
        }
    }

    *score = acc;
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int interpolation_stride_score(const int *arr, int n, int key, int stride, long long *score)
{
    if (arr == 0 || score == 0 || n <= 0) return -1;
    if (stride <= 0) stride = 1;

    int low = 0;
    int high = n - 1;
    int found = -1;
    long long acc = 0;

    while (low <= high && key >= arr[low] && key <= arr[high]) {
        int denom = arr[high] - arr[low];
        int pos;
        if (denom == 0) {
            pos = low;
        } else {
            long long num = (long long)(key - arr[low]) * (long long)(high - low);
            pos = low + (int)(num / denom);
        }

        if (pos < low) pos = low;
        if (pos > high) pos = high;

        int left = pos - stride;
        int right = pos + stride;
        if (left < low) left = low;
        if (right > high) right = high;

        for (int i = left; i <= right; i += stride) {
            long long diff = (long long)arr[i] - (long long)key;
            acc += (diff >= 0) ? diff : -diff;
        }

        if (arr[pos] == key) {
            found = pos;
            break;
        }
        if (arr[pos] < key) {
            low = pos + 1;
        } else {
            high = pos - 1;
        }

        if (high - low < stride) {
            int len = high - low + 1;
            if (len > 0) {
                size_t vlmax = __riscv_vsetvl_e64m8((size_t)len);
                vint64m8_t vacc = __riscv_vmv_v_x_i64m8(0, vlmax);

                int idx = low;
                int remaining = len;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);
                    vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(arr + idx), vl);

                    vint64m8_t vdiff = __riscv_vwsub_vx_i64m8(v, key, vl);
                    size_t vl64 = __riscv_vsetvl_e64m8(vl);
                    vint64m8_t vneg = __riscv_vneg_v_i64m8(vdiff, vl64);
                    vint64m8_t vabs = __riscv_vmax_vv_i64m8(vdiff, vneg, vl64);
                    vacc = __riscv_vadd_vv_i64m8(vacc, vabs, vl64);

                    idx += (int)vl;
                    remaining -= (int)vl;
                }

                vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t r = __riscv_vredsum_vs_i64m8_i64m1(vacc, z, vlmax);
                int64_t lane0 = 0;
                __riscv_vse64_v_i64m1(&lane0, r, 1);
                acc += (long long)lane0;
            }

            for (int j = low; j <= high; ++j) {
                if (arr[j] == key) found = j;
            }
            break;
        }
    }

    if (found < 0) {
        int k = 0;
        while (k < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - k));
            vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(arr + k), vl);
            vbool4_t m = __riscv_vmseq_vx_i32m8_b4(v, key, vl);
            if (__riscv_vcpop_m_b4(m, vl) != 0) {
                long first = __riscv_vfirst_m_b4(m, vl);
                found = k + (int)first;
                break;
            }
            k += (int)vl;
        }

        int limit = (found >= 0) ? found : (n - 1);
        int count_sel = (limit / stride) + 1;

        size_t vlmax = __riscv_vsetvl_e64m8((size_t)count_sel);
        vint64m8_t vacc = __riscv_vmv_v_x_i64m8(0, vlmax);

        int produced = 0;
        long bstride = (long)stride * 4L;
        while (produced < count_sel) {
            int remaining = count_sel - produced;
            size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);
            const int *base = arr + produced * stride;
            vint32m4_t v = __riscv_vlse32_v_i32m4((const int32_t *)base, bstride, vl);

            vint64m8_t vdiff = __riscv_vwsub_vx_i64m8(v, key, vl);
            size_t vl64 = __riscv_vsetvl_e64m8(vl);
            vint64m8_t vneg = __riscv_vneg_v_i64m8(vdiff, vl64);
            vint64m8_t vabs = __riscv_vmax_vv_i64m8(vdiff, vneg, vl64);
            vacc = __riscv_vadd_vv_i64m8(vacc, vabs, vl64);

            produced += (int)vl;
        }

        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t r = __riscv_vredsum_vs_i64m8_i64m1(vacc, z, vlmax);
        int64_t lane0 = 0;
        __riscv_vse64_v_i64m1(&lane0, r, 1);
        acc += (long long)lane0;
    }

    *score = acc;
    return found;
}
