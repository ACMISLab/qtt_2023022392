/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6517
 * Dataset record id: teacher::codenet_1c3fcb44fa91fd9e_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1c3fcb44fa91fd9e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int update_strided_topk_and_sum(const int *src, int n, int stride, int *topk, int k, int floor_value, long long *sum_out) {
    int i, j;
    int count = 0;
    long long sum = 0;

    if (!src || !topk || !sum_out || n <= 0 || stride <= 0 || k <= 0) {
        return 0;
    }

    for (i = 0; i < k; ++i) {
        topk[i] = 0x7fffffff;
    }

    for (i = 0; i < n; ++i) {
        int x = *(src + i * stride);
        if (x < floor_value) {
            x = floor_value;
        }

        if (count < k) {
            j = count - 1;
            while (j >= 0 && topk[j] > x) {
                topk[j + 1] = topk[j];
                --j;
            }
            topk[j + 1] = x;
            ++count;
        } else if (x < topk[k - 1]) {
            j = k - 2;
            while (j >= 0 && topk[j] > x) {
                topk[j + 1] = topk[j];
                --j;
            }
            topk[j + 1] = x;
        }
    }

    for (i = 0; i < count; ++i) {
        sum += topk[i];
    }

    *sum_out = sum;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_strided_topk_and_sum(const int *src, int n, int stride, int *topk, int k, int floor_value, long long *sum_out)
{
    int i, j;
    int count = 0;
    long long sum = 0;

    if (!src || !topk || !sum_out || n <= 0 || stride <= 0 || k <= 0) {
        return 0;
    }

    i = 0;
    while (i < k) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
        __riscv_vse32_v_i32m1((int32_t *)(topk + i), vmax, vl);
        i += (int)vl;
    }

    const int *p = src;
    for (i = 0; i < n; ++i, p += stride) {
        int x = *p;
        if (x < floor_value) {
            x = floor_value;
        }

        if (count < k) {
            j = count - 1;
            while (j >= 0 && topk[j] > x) {
                topk[j + 1] = topk[j];
                --j;
            }
            topk[j + 1] = x;
            ++count;
        } else if (x < topk[k - 1]) {
            j = k - 2;
            while (j >= 0 && topk[j] > x) {
                topk[j + 1] = topk[j];
                --j;
            }
            topk[j + 1] = x;
        }
    }

    if (count > 0) {
        int idx = 0;
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)count);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (idx < count) {
            size_t vl32 = __riscv_vsetvl_e32m1((size_t)(count - idx));
            vint32m1_t v32 = __riscv_vle32_v_i32m1((const int32_t *)(topk + idx), vl32);
            size_t vl64 = __riscv_vsetvl_e64m2(vl32);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl64);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl64);
            idx += (int)vl32;
        }

        size_t vl = __riscv_vsetvl_e64m2((size_t)count);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
        int64_t out = 0;
        __riscv_vse64_v_i64m1(&out, vred, 1);
        sum = (long long)out;
    }

    *sum_out = sum;
    return count;
}
