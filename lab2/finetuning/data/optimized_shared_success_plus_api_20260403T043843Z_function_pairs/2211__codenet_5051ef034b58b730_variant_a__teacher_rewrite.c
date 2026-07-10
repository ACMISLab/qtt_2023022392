/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2211
 * Dataset record id: teacher::codenet_5051ef034b58b730_variant_a::grounded_direct_v1
 * sample_id: codenet_5051ef034b58b730_variant_a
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
int build_strided_violation_prefix(const int *a, int n, int *prefix_penalty) {
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        prefix_penalty[i] = 0;
    }

    for (int step = 1; step < n; ++step) {
        int base = a[step - 1];
        for (int j = step * 2 - 1; j < n; j += step) {
            int diff = a[j] - base;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff > step) {
                prefix_penalty[j] += diff - step;
            }
        }
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        running += prefix_penalty[i];
        prefix_penalty[i] = running;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_violation_prefix(const int *a, int n, int *prefix_penalty)
{
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prefix_penalty + i), vz, vl);
        i += (int)vl;
    }

    for (int step = 1; step < n; ++step) {
        int base = a[step - 1];
        int start = step * 2 - 1;
        if (start >= n) {
            continue;
        }
        const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

        for (int j = start; j < n; ) {
            const int remaining = (n - 1 - j) / step + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            const int32_t *a_base = (const int32_t *)(a + j);
            int32_t *p_base = (int32_t *)(prefix_penalty + j);

            vint32m1_t va = __riscv_vlse32_v_i32m1(a_base, byte_stride, vl);
            vint32m1_t vp = __riscv_vlse32_v_i32m1(p_base, byte_stride, vl);

            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(va, base, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, vl), mneg, vl);

            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vabs, step, vl);
            vint32m1_t vexcess = __riscv_vsub_vx_i32m1(vabs, step, vl);
            vp = __riscv_vadd_vv_i32m1_m(mgt, vp, vexcess, vl);

            __riscv_vsse32_v_i32m1(p_base, byte_stride, vp, vl);

            j += (int)vl * step;
        }
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        running += prefix_penalty[i];
        prefix_penalty[i] = running;
    }

    return running;
}
