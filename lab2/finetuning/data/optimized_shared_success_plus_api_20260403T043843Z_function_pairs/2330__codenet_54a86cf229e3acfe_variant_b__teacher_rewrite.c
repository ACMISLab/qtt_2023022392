/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2330
 * Dataset record id: teacher::codenet_54a86cf229e3acfe_variant_b::grounded_direct_v1
 * sample_id: codenet_54a86cf229e3acfe_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
long long count_strict_partition_ways(int parts, int target, int max_value, long long table[parts + 1][target + 1]) {
    if (parts < 0 || target < 0 || max_value <= 0) {
        return 0;
    }
    if (parts == 0) {
        return target == 0 ? 1 : 0;
    }

    for (int i = 0; i <= parts; ++i) {
        for (int j = 0; j <= target; ++j) {
            table[i][j] = 0;
        }
    }

    table[0][0] = 1;

    for (int value = 1; value <= max_value; ++value) {
        int usable_parts = value < parts ? value : parts;
        for (int i = usable_parts; i >= 1; --i) {
            for (int sum = target; sum >= value; --sum) {
                table[i][sum] += table[i - 1][sum - value];
            }
        }
    }

    return table[parts][target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strict_partition_ways(int parts, int target, int max_value, long long table[parts + 1][target + 1]) {
    if (parts < 0 || target < 0 || max_value <= 0) {
        return 0;
    }
    if (parts == 0) {
        return target == 0 ? 1 : 0;
    }

    for (int i = 0; i <= parts; ++i) {
        long long *row = table[i];
        for (int j = 0; j <= target;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(target + 1 - j));
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(row + j), vzero, vl);
            j += (int)vl;
        }
    }

    table[0][0] = 1;

    for (int value = 1; value <= max_value; ++value) {
        int usable_parts = value < parts ? value : parts;
        for (int i = usable_parts; i >= 1; --i) {
            int n = target - value + 1;
            long long *dst_row = table[i] + value;
            long long *src_row = table[i - 1];
            for (int offset = 0; offset < n;) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - offset));
                vint64m1_t vdst = __riscv_vle64_v_i64m1((const int64_t *)(dst_row + offset), vl);
                vint64m1_t vsrc = __riscv_vle64_v_i64m1((const int64_t *)(src_row + offset), vl);
                vint64m1_t vsum = __riscv_vadd_vv_i64m1(vdst, vsrc, vl);
                __riscv_vse64_v_i64m1((int64_t *)(dst_row + offset), vsum, vl);
                offset += (int)vl;
            }
        }
    }

    return table[parts][target];
}
