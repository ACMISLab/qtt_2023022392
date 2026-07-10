/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2427
 * Dataset record id: teacher::codenet_5800a000fcc83539_variant_b::grounded_direct_v1
 * sample_id: codenet_5800a000fcc83539_variant_b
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
long long count_strict_combinations(int n, int s, int upper, long long *table) {
    if (table == 0 || n <= 0 || s <= 0 || upper <= 0) {
        return 0;
    }
    if (s >= n * upper) {
        return 0;
    }

    int stride = s + 1;
    for (int i = 0; i <= n; ++i) {
        int row = i * stride;
        for (int sum = 0; sum <= s; ++sum) {
            table[row + sum] = 0;
        }
    }
    table[0] = 1;

    for (int j = 1; j <= upper; ++j) {
        for (int i = n; i >= 1; --i) {
            int cur = i * stride;
            int prev = (i - 1) * stride;
            for (int sum = s; sum >= j; --sum) {
                table[cur + sum] += table[prev + (sum - j)];
            }
        }
    }

    return table[n * stride + s];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strict_combinations(int n, int s, int upper, long long *table)
{
    if (table == 0 || n <= 0 || s <= 0 || upper <= 0) {
        return 0;
    }
    if (s >= n * upper) {
        return 0;
    }

    int stride = s + 1;

    size_t total = (size_t)(n + 1) * (size_t)stride;
    for (size_t idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e64m1(total - idx);
        vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(table + idx), vz, vl);
        idx += vl;
    }

    table[0] = 1;

    int jmax = (upper < s) ? upper : s;
    for (int j = 1; j <= jmax; ++j) {
        int len = s - j + 1;
        for (int i = n; i >= 1; --i) {
            int cur = i * stride;
            int prev = (i - 1) * stride;
            int k = 0;
            while (k < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - k));
                vint64m1_t vdst = __riscv_vle64_v_i64m1((const int64_t *)(table + cur + j + k), vl);
                vint64m1_t vsrc = __riscv_vle64_v_i64m1((const int64_t *)(table + prev + k), vl);
                vint64m1_t vsum = __riscv_vadd_vv_i64m1(vdst, vsrc, vl);
                __riscv_vse64_v_i64m1((int64_t *)(table + cur + j + k), vsum, vl);
                k += (int)vl;
            }
        }
    }

    return table[n * stride + s];
}
