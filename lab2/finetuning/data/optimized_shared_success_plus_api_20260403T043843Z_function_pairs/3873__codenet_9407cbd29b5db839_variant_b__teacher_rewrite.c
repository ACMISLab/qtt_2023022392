/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3873
 * Dataset record id: teacher::codenet_9407cbd29b5db839_variant_b::grounded_direct_v1
 * sample_id: codenet_9407cbd29b5db839_variant_b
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
long long bounded_partition_count(int num, int target, int max_value, long long *workspace, int ld) {
    if (workspace == 0 || num < 0 || target < 0 || max_value < 0 || ld <= target) {
        return 0;
    }

    for (int r = 0; r <= num; ++r) {
        long long *row = workspace + (long long)r * ld;
        for (int c = 0; c <= target; ++c) {
            row[c] = 0;
        }
    }
    workspace[0] = 1;

    for (int v = 0; v <= max_value; ++v) {
        int k_limit = v + 1;
        if (k_limit > num) {
            k_limit = num;
        }

        for (int k = k_limit; k >= 1; --k) {
            long long *cur = workspace + (long long)k * ld;
            long long *prev = workspace + (long long)(k - 1) * ld;
            for (int s = target; s >= v; --s) {
                cur[s] += prev[s - v];
            }
        }
    }

    return workspace[(long long)num * ld + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long bounded_partition_count(int num, int target, int max_value, long long *workspace, int ld)
{
    if (workspace == 0 || num < 0 || target < 0 || max_value < 0 || ld <= target) {
        return 0;
    }

    int v_stop = max_value;
    if (v_stop > target) {
        v_stop = target;
    }

    const size_t cols = (size_t)target + 1;
    const size_t vlmax = __riscv_vsetvl_e64m1(cols);
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1((int64_t)0, vlmax);

    for (int r = 0; r <= num; ++r) {
        int64_t *row = (int64_t *)(workspace + (long long)r * ld);
        size_t off = 0;
        while (off < cols) {
            size_t vl = cols - off;
            if (vl > vlmax) {
                vl = vlmax;
            }
            __riscv_vse64_v_i64m1(row + off, vzero, vl);
            off += vl;
        }
    }
    workspace[0] = 1;

    for (int v = 0; v <= v_stop; ++v) {
        int k_limit = v + 1;
        if (k_limit > num) {
            k_limit = num;
        }

        for (int k = k_limit; k >= 1; --k) {
            int64_t *cur_base = (int64_t *)(workspace + (long long)k * ld + v);
            const int64_t *prev_base = (const int64_t *)(workspace + (long long)(k - 1) * ld);
            size_t rem = cols - (size_t)v;
            size_t off = 0;
            while (off < rem) {
                size_t vl = rem - off;
                if (vl > vlmax) {
                    vl = vlmax;
                }
                vint64m1_t cur_v = __riscv_vle64_v_i64m1(cur_base + off, vl);
                vint64m1_t prev_v = __riscv_vle64_v_i64m1(prev_base + off, vl);
                vint64m1_t sum_v = __riscv_vadd_vv_i64m1(cur_v, prev_v, vl);
                __riscv_vse64_v_i64m1(cur_base + off, sum_v, vl);
                off += vl;
            }
        }
    }

    return workspace[(long long)num * ld + target];
}
