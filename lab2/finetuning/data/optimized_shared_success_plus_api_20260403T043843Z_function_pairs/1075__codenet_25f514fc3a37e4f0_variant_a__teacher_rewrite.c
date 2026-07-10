/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1075
 * Dataset record id: teacher::codenet_25f514fc3a37e4f0_variant_a::grounded_direct_v1
 * sample_id: codenet_25f514fc3a37e4f0_variant_a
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
int build_relaxed_increasing_chain(const int *a, int n, int start, int stride, int min_gap, int *vis, long long *selected_sum) {
    if (a == 0 || vis == 0 || selected_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (start < 0) {
        start = 0;
    }
    if (start >= n) {
        *selected_sum = 0;
        return 0;
    }
    if (min_gap < 0) {
        min_gap = 0;
    }

    for (int i = 0; i < n; ++i) {
        vis[i] = 0;
    }

    int chosen = 0;
    int has_last = 0;
    int last = 0;
    int last_idx = -1;
    long long sum = 0;

    for (int i = start; i < n; i += stride) {
        int v = *(a + i);

        if (!has_last || (long long)v > (long long)last + (long long)min_gap) {
            vis[i] = 1;
            sum += (long long)v;
            last = v;
            last_idx = i;
            has_last = 1;
            chosen++;
        } else if (last_idx >= 0 &&
                   (long long)v < (long long)last &&
                   (long long)v + (long long)min_gap >= (long long)last) {
            vis[last_idx] = 0;
            vis[i] = 1;
            sum += (long long)v - (long long)last;
            last = v;
            last_idx = i;
        }
    }

    long long transition_gain = 0;
    int prev_idx = -1;
    for (int i = start; i < n; i += stride) {
        if (vis[i]) {
            if (prev_idx >= 0) {
                transition_gain += (long long)(a[i] - a[prev_idx]);
            }
            prev_idx = i;
        }
    }

    *selected_sum = sum + transition_gain;
    return chosen;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_relaxed_increasing_chain(const int *a, int n, int start, int stride, int min_gap, int *vis, long long *selected_sum)
{
    if (a == 0 || vis == 0 || selected_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (start < 0) {
        start = 0;
    }
    if (start >= n) {
        *selected_sum = 0;
        return 0;
    }
    if (min_gap < 0) {
        min_gap = 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(vis + i, vzero, vl);
        i += (int)vl;
    }

    int chosen = 0;
    int has_last = 0;
    int last = 0;
    int last_idx = -1;
    int first_selected_value = 0;
    int last_selected_value = 0;
    for (int i = start; i < n; i += stride) {
        int v = a[i];

        if (!has_last || (long long)v > (long long)last + (long long)min_gap) {
            vis[i] = 1;
            last = v;
            last_idx = i;
            has_last = 1;
            if (chosen == 0) {
                first_selected_value = v;
            }
            last_selected_value = v;
            chosen++;
        } else if (last_idx >= 0 &&
                   (long long)v < (long long)last &&
                   (long long)v + (long long)min_gap >= (long long)last) {
            vis[last_idx] = 0;
            vis[i] = 1;
            last = v;
            last_idx = i;
            if (chosen == 1) {
                first_selected_value = v;
            }
            last_selected_value = v;
        }
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int steps = ((n - 1 - start) / stride) + 1;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int t = 0; t < steps; t += (int)vlmax) {
        const int base = start + t * stride;
        const int remaining = steps - t;

        vint32m1_t vvals;
        vint32m1_t vvis;
        if (remaining >= (int)vlmax) {
            vvals = __riscv_vlse32_v_i32m1(a + base, byte_stride, vlmax);
            vvis = __riscv_vlse32_v_i32m1(vis + base, byte_stride, vlmax);
        } else {
            const vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
            vvals = __riscv_vlse32_v_i32m1_m(mask, a + base, byte_stride, vlmax);
            vvis = __riscv_vlse32_v_i32m1_m(mask, vis + base, byte_stride, vlmax);
            vvals = __riscv_vmerge_vvm_i32m1(vzero32, vvals, mask, vlmax);
            vvis = __riscv_vmerge_vvm_i32m1(vzero32, vvis, mask, vlmax);
        }

        const vint32m1_t vsel = __riscv_vmul_vv_i32m1(vvals, vvis, vlmax);
        const vint64m2_t wadd = __riscv_vwadd_vv_i64m2(vsel, vzero32, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, wadd, vlmax);
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    int64_t sum = 0;
    __riscv_vse64_v_i64m1(&sum, vred, 1);

    long long transition_gain = 0;
    if (chosen >= 2) {
        transition_gain = (long long)last_selected_value - (long long)first_selected_value;
    }

    *selected_sum = (long long)sum + transition_gain;
    return chosen;
}
