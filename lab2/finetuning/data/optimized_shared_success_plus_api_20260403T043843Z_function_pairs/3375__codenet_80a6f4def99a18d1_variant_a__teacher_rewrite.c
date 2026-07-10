/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3375
 * Dataset record id: teacher::codenet_80a6f4def99a18d1_variant_a::grounded_direct_v1
 * sample_id: codenet_80a6f4def99a18d1_variant_a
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
int count_bounded_combinations_strided(const int *values, int n, int stride, int pick_n, int sum_limit, int min_value, int *workspace, int workspace_len) {
    if (values == 0 || workspace == 0) return 0;
    if (n <= 0 || stride <= 0 || pick_n <= 0 || sum_limit < 0 || min_value >= 9) return 0;

    int cols = sum_limit + 1;
    int need = (pick_n + 1) * cols;
    if (workspace_len < need) return 0;

    for (int i = 0; i < need; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = values[i * stride];
        if (v <= min_value || v < 0 || v > 9 || v > sum_limit) {
            continue;
        }

        for (int k = pick_n; k >= 1; --k) {
            int *cur = workspace + k * cols;
            int *prev = workspace + (k - 1) * cols;

            for (int s = sum_limit; s >= v; --s) {
                int add = prev[s - v];
                if (add != 0) {
                    cur[s] += add;
                }
            }
        }
    }

    int total = 0;
    int *last = workspace + pick_n * cols;
    for (int s = 0; s <= sum_limit; ++s) {
        total += last[s];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_bounded_combinations_strided(const int *values, int n, int stride, int pick_n, int sum_limit, int min_value, int *workspace, int workspace_len)
{
    if (values == 0 || workspace == 0) return 0;
    if (n <= 0 || stride <= 0 || pick_n <= 0 || sum_limit < 0 || min_value >= 9) return 0;

    int cols = sum_limit + 1;
    int need = (pick_n + 1) * cols;
    if (workspace_len < need) return 0;

    for (int i = 0; i < need; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(need - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(workspace + i, vz, vl);
        i += (int)vl;
    }
    workspace[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = values[i * stride];
        if (v <= min_value || v < 0 || v > 9 || v > sum_limit) {
            continue;
        }

        int count = sum_limit - v + 1;
        for (int k = pick_n; k >= 1; --k) {
            int *cur = workspace + k * cols;
            int *prev = workspace + (k - 1) * cols;

            int t = 0;
            while (t < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
                vint32m1_t vc = __riscv_vle32_v_i32m1(cur + v + t, vl);
                vint32m1_t vp = __riscv_vle32_v_i32m1(prev + t, vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(vc, vp, vl);
                __riscv_vse32_v_i32m1(cur + v + t, vs, vl);
                t += (int)vl;
            }
        }
    }

    int *last = workspace + pick_n * cols;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    const vuint32m1_t vid_u = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int s = 0; s < cols; s += (int)vlmax) {
        const size_t rem = (size_t)(cols - s);
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid_u, (uint32_t)rem, vlmax);
        const vint32m1_t v = __riscv_vle32_v_i32m1_m(m, last + s, vlmax);
        vsum = __riscv_vadd_vv_i32m1_m(m, vsum, v, vlmax);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
