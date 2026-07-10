/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1443
 * Dataset record id: teacher::codenet_342e8d26980d9cc9_variant_a::grounded_direct_v1
 * sample_id: codenet_342e8d26980d9cc9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long damped_strided_track_sum(const int *src, int *state, int n, int stride, int rise_div, int fall_div, int max_step)
{
    long long total = 0;
    if (src == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (rise_div <= 0) {
        rise_div = 1;
    }
    if (fall_div <= 0) {
        fall_div = 1;
    }
    if (max_step <= 0) {
        max_step = 1;
    }

    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int x = *(src + idx);
        int s = *(state + idx);

        if (x > s) {
            int delta = x - s;
            int step = delta / rise_div;
            if (step < 1) {
                step = 1;
            }
            if (step > max_step) {
                step = max_step;
            }
            s += step;
        } else if (x < s) {
            int delta = s - x;
            int step = delta / fall_div;
            if (step < 1) {
                step = 1;
            }
            if (step > max_step) {
                step = max_step;
            }
            s -= step;
        }

        *(state + idx) = s;

        if ((s & 1) == 0) {
            total += s;
        } else {
            total += (long long)(s - x);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long damped_strided_track_sum(const int *src, int *state, int n, int stride, int rise_div, int fall_div,
                                  int max_step)
{
    if (src == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (rise_div <= 0) {
        rise_div = 1;
    }
    if (fall_div <= 0) {
        fall_div = 1;
    }
    if (max_step <= 0) {
        max_step = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vtotal = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n;) {
        size_t remaining = (size_t)(n - i);
        size_t vl = (remaining >= vlmax) ? vlmax : __riscv_vsetvl_e32m1(remaining);

        int base_index = i * stride;
        const int *src_base = src + base_index;
        int *state_base = state + base_index;

        vint32m1_t vx = __riscv_vlse32_v_i32m1(src_base, byte_stride, vl);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(state_base, byte_stride, vl);

        vbool32_t mask_up = __riscv_vmsgt_vv_i32m1_b32(vx, vs, vl);
        vbool32_t mask_down = __riscv_vmslt_vv_i32m1_b32(vx, vs, vl);

        vint32m1_t delta_up = __riscv_vsub_vv_i32m1(vx, vs, vl);
        vint32m1_t step_up = __riscv_vdiv_vx_i32m1(delta_up, rise_div, vl);
        step_up = __riscv_vmax_vx_i32m1(step_up, 1, vl);
        step_up = __riscv_vmin_vx_i32m1(step_up, max_step, vl);

        vint32m1_t delta_down = __riscv_vsub_vv_i32m1(vs, vx, vl);
        vint32m1_t step_down = __riscv_vdiv_vx_i32m1(delta_down, fall_div, vl);
        step_down = __riscv_vmax_vx_i32m1(step_down, 1, vl);
        step_down = __riscv_vmin_vx_i32m1(step_down, max_step, vl);

        vint32m1_t s_new = vs;
        s_new = __riscv_vadd_vv_i32m1_m(mask_up, s_new, step_up, vl);
        s_new = __riscv_vsub_vv_i32m1_m(mask_down, s_new, step_down, vl);

        __riscv_vsse32_v_i32m1(state_base, byte_stride, s_new, vl);

        vint32m1_t diff = __riscv_vsub_vv_i32m1(s_new, vx, vl);
        vint32m1_t lsb = __riscv_vand_vx_i32m1(s_new, 1, vl);
        vbool32_t mask_even = __riscv_vmseq_vx_i32m1_b32(lsb, 0, vl);
        vint32m1_t contrib = diff;
        contrib = __riscv_vadd_vv_i32m1_m(mask_even, contrib, vx, vl);

        vint64m2_t contrib64 = __riscv_vwadd_vx_i64m2(contrib, 0, vl);
        vtotal = __riscv_vadd_vv_i64m2(vtotal, contrib64, vl);

        i += (int)vl;
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vtotal, vinit, vlmax);
    return __riscv_vmv_x_s_i64m1_i64(vsum);
}
