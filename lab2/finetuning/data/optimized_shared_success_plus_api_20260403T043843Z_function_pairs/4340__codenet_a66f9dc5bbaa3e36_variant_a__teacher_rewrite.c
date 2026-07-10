/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4340
 * Dataset record id: teacher::codenet_a66f9dc5bbaa3e36_variant_a::grounded_direct_v1
 * sample_id: codenet_a66f9dc5bbaa3e36_variant_a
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
int count_k_pick_sum_patterns(const int *values, int n, int k, int max_sum, int *sum_flags)
{
    if (values == 0 || sum_flags == 0 || n <= 0 || k <= 0 || max_sum < 0) {
        return 0;
    }

    int width = max_sum + 1;
    int rows = k + 1;
    int ways[rows * width];
    for (int i = 0; i < rows * width; ++i) {
        ways[i] = 0;
    }
    ways[0] = 1;

    for (int st = 0; st < n; ++st) {
        int val = *(values + st);
        if (val < 0 || val > max_sum) {
            continue;
        }
        for (int picked = k - 1; picked >= 0; --picked) {
            int from_base = picked * width;
            int to_base = (picked + 1) * width;
            for (int s = 0; s + val <= max_sum; ++s) {
                int prev = ways[from_base + s];
                if (prev != 0) {
                    ways[to_base + s + val] += prev;
                }
            }
        }
    }

    int total_patterns = 0;
    int last_base = k * width;
    for (int s = 0; s <= max_sum; ++s) {
        int w = ways[last_base + s];
        sum_flags[s] = (w > 0) ? 1 : 0;
        total_patterns += w;
    }

    return total_patterns;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_k_pick_sum_patterns(const int *values, int n, int k, int max_sum, int *sum_flags)
{
    if (values == 0 || sum_flags == 0 || n <= 0 || k <= 0 || max_sum < 0) {
        return 0;
    }

    int width = max_sum + 1;
    int rows = k + 1;
    int ways[rows * width];

    int total_cells = rows * width;
    for (int i = 0; i < total_cells; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_cells - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(ways + i), vz, vl);
        i += (int)vl;
    }
    ways[0] = 1;

    for (int st = 0; st < n; ++st) {
        int val = values[st];
        if (val < 0 || val > max_sum) {
            continue;
        }

        int span = max_sum - val + 1;
        for (int picked = k - 1; picked >= 0; --picked) {
            int from_base = picked * width;
            int to_base = (picked + 1) * width + val;

            for (int s = 0; s < span; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - s));
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(ways + from_base + s), vl);
                vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)(ways + to_base + s), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vprev, vl);
                __riscv_vse32_v_i32m1((int32_t *)(ways + to_base + s), vsum, vl);
                s += (int)vl;
            }
        }
    }

    int last_base = k * width;
    int s = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    while (s + (int)vlmax <= width) {
        vint32m1_t vways = __riscv_vle32_v_i32m1((const int32_t *)(ways + last_base + s), vlmax);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vways, 0, vlmax);
        vint32m1_t vflags = __riscv_vmerge_vvm_i32m1(vzero, vone, mpos, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)(sum_flags + s), vflags, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vways, vlmax);
        s += (int)vlmax;
    }

    int remaining = width - s;
    if (remaining) {
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
        vint32m1_t vways = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(ways + last_base + s), vlmax);
        vways = __riscv_vmerge_vvm_i32m1(vzero, vways, m, vlmax);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vways, 0, vlmax);
        vint32m1_t vflags = __riscv_vmerge_vvm_i32m1(vzero, vone, mpos, vlmax);
        __riscv_vse32_v_i32m1_m(m, (int32_t *)(sum_flags + s), vflags, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vways, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
