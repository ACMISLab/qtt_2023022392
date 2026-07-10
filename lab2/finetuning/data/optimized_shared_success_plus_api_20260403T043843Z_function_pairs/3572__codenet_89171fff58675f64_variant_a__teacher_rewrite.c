/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3572
 * Dataset record id: teacher::codenet_89171fff58675f64_variant_a::grounded_direct_v1
 * sample_id: codenet_89171fff58675f64_variant_a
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
int count_decreasing_sum_paths(const int *caps, int n, int first_bound, int target, int stride) {
    if (target < 0 || first_bound < 0 || stride <= 0) return 0;
    if (n == 0) return target == 0 ? 1 : 0;
    if (caps == 0) return 0;

    int width = first_bound + 1;
    int sums = target + 1;
    int cells = width * sums;
    unsigned long long prev[cells];
    unsigned long long curr[cells];

    for (int b = 0; b < width; ++b) {
        for (int s = 0; s < sums; ++s) {
            prev[b * sums + s] = (s == 0) ? 1ULL : 0ULL;
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        int cap = caps[i * stride];
        if (cap < 0) return 0;

        for (int b = 0; b < width; ++b) {
            for (int s = 0; s < sums; ++s) {
                int upper = b - 1;
                if (cap < upper) upper = cap;
                if (s < upper) upper = s;

                unsigned long long ways = 0ULL;
                for (int x = 0; x <= upper; ++x) {
                    ways += prev[x * sums + (s - x)];
                }

                if (ways > 2147483647ULL) ways = 2147483647ULL;
                curr[b * sums + s] = ways;
            }
        }

        for (int k = 0; k < cells; ++k) {
            prev[k] = curr[k];
        }
    }

    return (int)prev[first_bound * sums + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_decreasing_sum_paths(const int *caps, int n, int first_bound, int target, int stride)
{
    if (target < 0 || first_bound < 0 || stride <= 0) return 0;
    if (n == 0) return target == 0 ? 1 : 0;
    if (caps == 0) return 0;

    int width = first_bound + 1;
    int sums = target + 1;
    int cells = width * sums;
    unsigned long prev[cells];
    unsigned long curr[cells];

    for (int b = 0; b < width; ++b) {
        int row_base = b * sums;
        prev[row_base] = 1UL;
        for (int s = 1; s < sums; ) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(sums - s));
            vuint64m2_t vz = __riscv_vmv_v_x_u64m2(0UL, vl);
            __riscv_vse64_v_u64m2(prev + row_base + s, vz, vl);
            s += (int)vl;
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        int cap = caps[i * stride];
        if (cap < 0) return 0;

        for (int b = 0; b < width; ++b) {
            int row_base = b * sums;

            for (int t = 0; t < sums; ) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(sums - t));
                vuint64m2_t vz = __riscv_vmv_v_x_u64m2(0UL, vl);
                __riscv_vse64_v_u64m2(curr + row_base + t, vz, vl);
                t += (int)vl;
            }

            int upper = b - 1;
            if (cap < upper) upper = cap;
            if (upper < 0) continue;
            if (upper > sums - 1) upper = sums - 1;

            for (int x = 0; x <= upper; ++x) {
                int src_base = x * sums;
                int dst_base = row_base + x;
                int len = sums - x;

                for (int off = 0; off < len; ) {
                    size_t vl = __riscv_vsetvl_e64m2((size_t)(len - off));
                    vuint64m2_t vsrc = __riscv_vle64_v_u64m2(prev + src_base + off, vl);
                    vuint64m2_t vdst = __riscv_vle64_v_u64m2(curr + dst_base + off, vl);
                    vuint64m2_t vsum = __riscv_vadd_vv_u64m2(vdst, vsrc, vl);
                    vsum = __riscv_vminu_vx_u64m2(vsum, 2147483647UL, vl);
                    __riscv_vse64_v_u64m2(curr + dst_base + off, vsum, vl);
                    off += (int)vl;
                }
            }
        }

        for (int k = 0; k < cells; ) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(cells - k));
            vuint64m2_t v = __riscv_vle64_v_u64m2(curr + k, vl);
            __riscv_vse64_v_u64m2(prev + k, v, vl);
            k += (int)vl;
        }
    }

    return (int)prev[first_bound * sums + target];
}
