/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0560
 * Dataset record id: teacher::codenet_22bd52f3da55ebb7_variant_b::grounded_direct_v1
 * sample_id: codenet_22bd52f3da55ebb7_variant_b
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
long long count_descending_sum_ways(int terms, int target, int upper_bound) {
    if (terms < 0 || target < 0 || upper_bound < 0) return 0;
    if (terms == 0) return target == 0 ? 1 : 0;
    if (terms > upper_bound + 1) return 0;

    long long ways[terms + 1][target + 1];
    for (int i = 0; i <= terms; ++i) {
        for (int s = 0; s <= target; ++s) {
            ways[i][s] = 0;
        }
    }

    ways[0][0] = 1;
    for (int x = upper_bound; x >= 0; --x) {
        for (int k = terms; k >= 1; --k) {
            for (int s = target; s >= x; --s) {
                ways[k][s] += ways[k - 1][s - x];
            }
        }
    }

    return ways[terms][target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_descending_sum_ways(int terms, int target, int upper_bound)
{
    if (terms < 0 || target < 0 || upper_bound < 0) return 0;
    if (terms == 0) return target == 0 ? 1 : 0;
    if (terms > upper_bound + 1) return 0;

    int64_t ways[terms + 1][target + 1];

    for (int i = 0; i <= terms; ++i) {
        int s = 0;
        while (s <= target) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(target + 1 - s));
            vint64m2_t vz = __riscv_vmv_v_x_i64m2(0, vl);
            __riscv_vse64_v_i64m2(&ways[i][s], vz, vl);
            s += (int)vl;
        }
    }

    ways[0][0] = 1;

    for (int x = upper_bound; x >= 0; --x) {
        if (x > target) continue;
        int span = target - x + 1;

        for (int k = terms; k >= 1; --k) {
            int off = 0;
            while (off < span) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(span - off));
                int64_t *dst = &ways[k][x + off];
                const int64_t *src = &ways[k - 1][off];
                vint64m2_t vd = __riscv_vle64_v_i64m2(dst, vl);
                vint64m2_t vs = __riscv_vle64_v_i64m2(src, vl);
                vint64m2_t vr = __riscv_vadd_vv_i64m2(vd, vs, vl);
                __riscv_vse64_v_i64m2(dst, vr, vl);
                off += (int)vl;
            }
        }
    }

    return (long long)ways[terms][target];
}
