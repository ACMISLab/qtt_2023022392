/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6634
 * Dataset record id: teacher::codenet_0cfe8809d3b8560c_variant_a::grounded_direct_v1
 * sample_id: codenet_0cfe8809d3b8560c_variant_a
 * split: val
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
long long stride_balance_and_pack(int *data, int n, int stride, int threshold) {
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int offset = 0; offset < stride && offset + stride < n; ++offset) {
        for (int i = offset; i + stride < n; i += stride) {
            int *cur = data + i;
            int *nxt = cur + stride;
            long long gap = (long long)(*cur) - (long long)(*nxt);

            if (gap > (long long)threshold) {
                int shift = (int)((gap - (long long)threshold) / 2);
                *cur -= shift;
                *nxt += shift;
            }
        }
    }

    long long sum = 0;
    int write = 0;

    for (int i = 0; i < n; ++i) {
        int v = data[i];
        if (v >= threshold) {
            data[write++] = v;
            sum += (long long)v;
        }
    }

    for (int i = write; i < n; ++i) {
        data[i] = 0;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_balance_and_pack(int *data, int n, int stride, int threshold)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int offset = 0; offset < stride && offset + stride < n; ++offset) {
        for (int i = offset; i + stride < n; i += stride) {
            int *cur = data + i;
            int *nxt = cur + stride;
            long long gap = (long long)(*cur) - (long long)(*nxt);

            if (gap > (long long)threshold) {
                int shift = (int)((gap - (long long)threshold) / 2);
                *cur -= shift;
                *nxt += shift;
            }
        }
    }

    int write = 0;
    for (int i = 0; i < n; ++i) {
        int v = data[i];
        if (v >= threshold) {
            data[write++] = v;
        }
    }

    long long sum = 0;
    if (write > 0) {
        size_t init_vl32 = __riscv_vsetvl_e32m1((size_t)write);
        size_t init_vl64 = __riscv_vsetvl_e64m2(init_vl32);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, init_vl64);

        int idx = 0;
        while (idx < write) {
            size_t avl = (size_t)(write - idx);
            size_t vl32 = __riscv_vsetvl_e32m1(avl);
            vint32m1_t v32 = __riscv_vle32_v_i32m1((const int32_t *)(data + idx), vl32);

            size_t vl64 = __riscv_vsetvl_e64m2(vl32);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl64);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl64);
            idx += (int)vl32;
        }

        size_t vl64 = __riscv_vsetvl_e64m2(init_vl64);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl64);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl64);

        int64_t out = 0;
        (void)__riscv_vsetvl_e64m1(1);
        __riscv_vse64_v_i64m1(&out, vred, 1);
        sum = (long long)out;
    }

    int z = write;
    while (z < n) {
        size_t avl = (size_t)(n - z);
        size_t vl = __riscv_vsetvl_e32m1(avl);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(data + z), vz, vl);
        z += (int)vl;
    }

    return sum;
}
