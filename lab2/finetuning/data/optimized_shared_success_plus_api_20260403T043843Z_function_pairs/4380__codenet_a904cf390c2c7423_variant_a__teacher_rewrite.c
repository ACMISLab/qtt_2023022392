/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4380
 * Dataset record id: teacher::codenet_a904cf390c2c7423_variant_a::grounded_direct_v1
 * sample_id: codenet_a904cf390c2c7423_variant_a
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
long long count_increasing_sum_plans(const int *steps, int n, int picks, int limit, long long *workspace) {
    if (picks < 0 || limit < 0 || n < 0 || workspace == 0) {
        return 0;
    }
    if (picks == 0) {
        return 1;
    }
    if (steps == 0 || n == 0 || picks > n) {
        return 0;
    }

    int width = limit + 1;
    int total_cells = (picks + 1) * width;
    for (int i = 0; i < total_cells; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = steps[i];
        if (v <= 0 || v > limit) {
            continue;
        }

        for (int used = picks - 1; used >= 0; --used) {
            long long *prev = workspace + used * width;
            long long *next = prev + width;

            for (int sum = limit - v; sum >= 0; --sum) {
                if (prev[sum] != 0) {
                    next[sum + v] += prev[sum];
                }
            }
        }
    }

    long long total = 0;
    long long *row = workspace + picks * width;
    for (int sum = 0; sum <= limit; ++sum) {
        total += row[sum];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_increasing_sum_plans(const int *steps, int n, int picks, int limit, long long *workspace)
{
    if (picks < 0 || limit < 0 || n < 0 || workspace == 0) {
        return 0;
    }
    if (picks == 0) {
        return 1;
    }
    if (steps == 0 || n == 0 || picks > n) {
        return 0;
    }

    int width = limit + 1;
    int total_cells = (picks + 1) * width;

    for (int i = 0; i < total_cells; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(total_cells - i));
        vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(workspace + i), vz, vl);
        i += (int)vl;
    }
    workspace[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = steps[i];
        if (v <= 0 || v > limit) {
            continue;
        }

        int max_sum = limit - v;
        for (int used = picks - 1; used >= 0; --used) {
            long long *prev = workspace + used * width;
            long long *next = prev + width;

            for (int sum = 0; sum <= max_sum; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(max_sum - sum + 1));
                vint64m1_t vp = __riscv_vle64_v_i64m1((const int64_t *)(prev + sum), vl);
                vint64m1_t vn = __riscv_vle64_v_i64m1((const int64_t *)(next + sum + v), vl);
                vn = __riscv_vadd_vv_i64m1(vn, vp, vl);
                __riscv_vse64_v_i64m1((int64_t *)(next + sum + v), vn, vl);
                sum += (int)vl;
            }
        }
    }

    long long *row = workspace + picks * width;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)width);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int sum = 0;
    int vlmax_i = (int)vlmax;
    for (; sum + vlmax_i <= width; sum += vlmax_i) {
        vint64m1_t vr = __riscv_vle64_v_i64m1((const int64_t *)(row + sum), vlmax);
        vacc = __riscv_vadd_vv_i64m1(vacc, vr, vlmax);
    }
    if (sum < width) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(width - sum));
        vint64m1_t vr = __riscv_vle64_v_i64m1((const int64_t *)(row + sum), vl);
        vacc = __riscv_vadd_vv_i64m1_tu(vacc, vacc, vr, vl);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    int64_t total = 0;
    __riscv_vse64_v_i64m1(&total, vred, 1);
    return (long long)total;
}
