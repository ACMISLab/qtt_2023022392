/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6773
 * Dataset record id: teacher::codenet_46ae23520cfc7f84_variant_b::grounded_direct_v1
 * sample_id: codenet_46ae23520cfc7f84_variant_b
 * split: val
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
int count_bounded_patterns_dp(int minUsbl, int maxUsbl, int n, int s, int *workspace, int workspace_len) {
    if (workspace == 0 || minUsbl > maxUsbl || n < 0 || s < 0) {
        return 0;
    }

    int rows = n + 1;
    int cols = s + 1;
    long long need = (long long)rows * (long long)cols;
    if (need > (long long)workspace_len) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            workspace[base + c] = 0;
        }
    }

    workspace[0] = 1;

    for (int part = 1; part <= n; ++part) {
        int prev_base = (part - 1) * cols;
        int cur_base = part * cols;

        for (int sum = 0; sum <= s; ++sum) {
            int left = sum - maxUsbl;
            if (left < 0) {
                left = 0;
            }

            int right = sum - minUsbl;
            if (right < 0) {
                workspace[cur_base + sum] = 0;
                continue;
            }

            int ways = 0;
            for (int t = left; t <= right; ++t) {
                ways += workspace[prev_base + t];
            }
            workspace[cur_base + sum] = ways;
        }
    }

    return workspace[n * cols + s];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_bounded_patterns_dp(int minUsbl, int maxUsbl, int n, int s, int *workspace, int workspace_len)
{
    if (workspace == 0 || minUsbl > maxUsbl || n < 0 || s < 0) {
        return 0;
    }

    int rows = n + 1;
    int cols = s + 1;
    long long need = (long long)rows * (long long)cols;
    if (need > (long long)workspace_len) {
        return 0;
    }

    int total = (int)need;
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(workspace + i), vz, vl);
        i += (int)vl;
    }

    workspace[0] = 1;

    for (int part = 1; part <= n; ++part) {
        int prev_base = (part - 1) * cols;
        int cur_base = part * cols;
        const int *prev = workspace + prev_base;
        int *cur = workspace + cur_base;

        int *prefix = (int *)__builtin_alloca((size_t)(cols + 1) * sizeof(int));
        prefix[0] = 0;
        for (int i = 0; i < cols; ++i) {
            prefix[i + 1] = prefix[i] + prev[i];
        }

        int sum = 0;

        int zero_end = minUsbl;
        if (zero_end > cols)
            zero_end = cols;
        while (sum < zero_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(zero_end - sum));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(cur + sum), vz, vl);
            sum += (int)vl;
        }

        int mid_end = maxUsbl;
        if (mid_end > cols)
            mid_end = cols;
        while (sum < mid_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_end - sum));
            const int32_t *p = (const int32_t *)(prefix + (sum - minUsbl + 1));
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            __riscv_vse32_v_i32m1((int32_t *)(cur + sum), v, vl);
            sum += (int)vl;
        }

        while (sum < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - sum));
            const int32_t *pa = (const int32_t *)(prefix + (sum - minUsbl + 1));
            const int32_t *pb = (const int32_t *)(prefix + (sum - maxUsbl));
            vint32m1_t va = __riscv_vle32_v_i32m1(pa, vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1(pb, vl);
            vint32m1_t v = __riscv_vsub_vv_i32m1(va, vb, vl);
            __riscv_vse32_v_i32m1((int32_t *)(cur + sum), v, vl);
            sum += (int)vl;
        }
    }

    return workspace[n * cols + s];
}
