/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6429
 * Dataset record id: teacher::codenet_4dbdf8c008bdf8d0_variant_a::minimal_main_loop_v1
 * sample_id: codenet_4dbdf8c008bdf8d0_variant_a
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
int bounded_stride_subset_search(const int *values, int n, int prev, int depth, int max_depth, int current_sum, int limit, int stride, int *best_sum) {
    if (values == 0 || best_sum == 0 || n <= 0 || max_depth < 0) return 0;
    if (current_sum > limit || depth > max_depth) return 0;

    int step = stride > 0 ? stride : 1;
    int optimistic_gain = 0;
    for (int j = prev + 1; j < n; j += step) {
        int v = *(values + j);
        if (v > 0) optimistic_gain += v;
    }
    if (current_sum + optimistic_gain <= *best_sum) return 0;

    if (current_sum > *best_sum) *best_sum = current_sum;
    if (depth == max_depth) return 1;

    int explored = 0;
    for (int i = prev + 1; i < n; i += step) {
        int v = values[i];
        int next_sum = current_sum + v;

        if (next_sum <= limit) {
            explored += bounded_stride_subset_search(values, n, i, depth + 1, max_depth, next_sum, limit, step, best_sum);
        } else if (v > 1 && (i - prev) > 1) {
            int softened_sum = current_sum + v / 2;
            if (softened_sum <= limit) {
                explored += bounded_stride_subset_search(values, n, i, depth + 1, max_depth, softened_sum, limit, step, best_sum);
            }
        }
    }

    return explored;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bounded_stride_subset_search(const int *values, int n, int prev, int depth, int max_depth, int current_sum, int limit, int stride, int *best_sum)
{
    if (values == 0 || best_sum == 0 || n <= 0 || max_depth < 0) return 0;
    if (current_sum > limit || depth > max_depth) return 0;

    int step = stride > 0 ? stride : 1;
    int optimistic_gain = 0;

    int start = prev + 1;
    if (start < n) {
        int count = (n - start + step - 1) / step;
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= count; i += (int)vlmax) {
            const int32_t *base = (const int32_t *)(values + start + i * step);
            vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vlmax);
            vacc = __riscv_vadd_vv_i32m1_m(mpos, vacc, vs, vlmax);
        }

        vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        optimistic_gain = __riscv_vmv_x_s_i32m1_i32(v_sum);

        for (int j = start + i * step; j < n; j += step) {
            int v = values[j];
            if (v > 0) optimistic_gain += v;
        }
    }

    if (current_sum + optimistic_gain <= *best_sum) return 0;

    if (current_sum > *best_sum) *best_sum = current_sum;
    if (depth == max_depth) return 1;

    int explored = 0;
    for (int i = prev + 1; i < n; i += step) {
        int v = values[i];
        int next_sum = current_sum + v;

        if (next_sum <= limit) {
            explored += bounded_stride_subset_search(values, n, i, depth + 1, max_depth, next_sum, limit, step, best_sum);
        } else if (v > 1 && (i - prev) > 1) {
            int softened_sum = current_sum + v / 2;
            if (softened_sum <= limit) {
                explored += bounded_stride_subset_search(values, n, i, depth + 1, max_depth, softened_sum, limit, step, best_sum);
            }
        }
    }

    return explored;
}
