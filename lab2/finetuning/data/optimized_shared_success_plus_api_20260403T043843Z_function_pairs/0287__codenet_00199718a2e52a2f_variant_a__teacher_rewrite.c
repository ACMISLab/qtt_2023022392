/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0287
 * Dataset record id: teacher::codenet_00199718a2e52a2f_variant_a::grounded_direct_v1
 * sample_id: codenet_00199718a2e52a2f_variant_a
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
int build_unique_stride_profile(const int *arr, int n, int stride, int *unique_vals, int max_unique, long long *profile_sum) {
    int pos = 0;
    int unique_count = 0;
    int has_last = 0;
    int last_item = 0;
    long long acc = 0;

    if (stride <= 0) {
        stride = 1;
    }

    while (pos < n) {
        int item = arr[pos];

        if ((pos % stride) != 0) {
            pos += 1;
            continue;
        }

        while (pos + 1 < n && arr[pos + 1] == item) {
            pos += 1;
        }

        if (!has_last || item != last_item) {
            if (unique_count < max_unique) {
                unique_vals[unique_count] = item;
            }
            unique_count += 1;
            has_last = 1;
            last_item = item;
        }

        if (item >= 0) {
            acc += (long long)item * (long long)item;
        } else {
            acc += -(long long)item;
        }

        pos += 1;
    }

    if (profile_sum != 0) {
        *profile_sum = acc;
    }

    return unique_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_unique_stride_profile(const int *arr, int n, int stride, int *unique_vals, int max_unique, long long *profile_sum)
{
    int pos = 0;
    int unique_count = 0;
    int has_last = 0;
    int last_item = 0;
    long long acc = 0;
    int32_t item_buf[64];
    int item_count = 0;

    if (stride <= 0) {
        stride = 1;
    }

    while (pos < n) {
        int item = arr[pos];

        if ((pos % stride) != 0) {
            pos += 1;
            continue;
        }

        while (pos + 1 < n && arr[pos + 1] == item) {
            pos += 1;
        }

        if (!has_last || item != last_item) {
            if (unique_count < max_unique) {
                unique_vals[unique_count] = item;
            }
            unique_count += 1;
            has_last = 1;
            last_item = item;
        }

        item_buf[item_count] = item;
        item_count += 1;

        if (item_count == 64) {
            int k = 0;
            while (k < item_count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(item_count - k));
                vint32m1_t v = __riscv_vle32_v_i32m1(&item_buf[k], vl);
                vbool32_t ge0 = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);

                vint64m2_t vsq = __riscv_vwmul_vv_i64m2(v, v, vl);
                vint64m2_t vwide = __riscv_vsext_vf2_i64m2(v, vl);
                vint64m2_t vabs = __riscv_vneg_v_i64m2(vwide, vl);
                vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vabs, vsq, ge0, vl);

                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vcontrib, vzero, vl);
                int64_t partial = 0;
                __riscv_vse64_v_i64m1(&partial, vred, 1);
                acc += (long long)partial;
                k += (int)vl;
            }
            item_count = 0;
        }

        pos += 1;
    }

    if (item_count > 0) {
        int k = 0;
        while (k < item_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(item_count - k));
            vint32m1_t v = __riscv_vle32_v_i32m1(&item_buf[k], vl);
            vbool32_t ge0 = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);

            vint64m2_t vsq = __riscv_vwmul_vv_i64m2(v, v, vl);
            vint64m2_t vwide = __riscv_vsext_vf2_i64m2(v, vl);
            vint64m2_t vabs = __riscv_vneg_v_i64m2(vwide, vl);
            vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vabs, vsq, ge0, vl);

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vcontrib, vzero, vl);
            int64_t partial = 0;
            __riscv_vse64_v_i64m1(&partial, vred, 1);
            acc += (long long)partial;
            k += (int)vl;
        }
    }

    if (profile_sum != 0) {
        *profile_sum = acc;
    }

    return unique_count;
}
