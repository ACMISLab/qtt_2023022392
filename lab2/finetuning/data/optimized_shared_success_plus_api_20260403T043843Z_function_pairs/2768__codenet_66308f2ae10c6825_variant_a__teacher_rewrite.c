/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2768
 * Dataset record id: teacher::codenet_66308f2ae10c6825_variant_a::grounded_direct_v1
 * sample_id: codenet_66308f2ae10c6825_variant_a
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
int reduce_strided_multiples(const int *src, int *state, int n, int stride, int limit) {
    int total = 0;
    if (n <= 2 || stride <= 0 || limit < 0) {
        return 0;
    }

    for (int base = 2; base < n; ++base) {
        int pivot = src[base * stride];
        if (pivot <= 0) {
            continue;
        }

        for (int j = base + base; j < n; j += base) {
            int offset = j * stride;
            int updated = state[j] + src[offset] - pivot;

            if (updated > limit) {
                state[j] = limit;
                total += limit;
            } else if (updated < -limit) {
                state[j] = -limit;
                total -= limit;
            } else {
                state[j] = updated;
                total += updated;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_multiples(const int *src, int *state, int n, int stride, int limit) {
    int total = 0;
    if (n <= 2 || stride <= 0 || limit < 0) {
        return 0;
    }

    for (int base = 2; base < n; ++base) {
        int pivot = src[base * stride];
        if (pivot <= 0) {
            continue;
        }

        int max_k = (n - 1) / base;
        if (max_k < 2) {
            continue;
        }

        int count = max_k - 1; // k = 2..max_k
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        ptrdiff_t state_stride_bytes = (ptrdiff_t)base * (ptrdiff_t)sizeof(int);
        ptrdiff_t src_stride_bytes = (ptrdiff_t)base * (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        int processed = 0;
        while (processed < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
            int k0 = processed + 2;

            vint32m1_t vstate = __riscv_vlse32_v_i32m1(state + k0 * base, state_stride_bytes, vl);
            vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src + k0 * base * stride, src_stride_bytes, vl);
            vint32m1_t vupdated =
                __riscv_vsub_vx_i32m1(__riscv_vadd_vv_i32m1(vstate, vsrc, vl), pivot, vl);

            vint32m1_t vclamped = __riscv_vmax_vx_i32m1(vupdated, -limit, vl);
            vclamped = __riscv_vmin_vx_i32m1(vclamped, limit, vl);

            __riscv_vsse32_v_i32m1(state + k0 * base, state_stride_bytes, vclamped, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vclamped, vl);

            processed += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        total += __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return total;
}
