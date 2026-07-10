/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1901
 * Dataset record id: teacher::codenet_4431f921fd3f072a_variant_a::grounded_direct_v1
 * sample_id: codenet_4431f921fd3f072a_variant_a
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
int max_strided_segment_score(const int *a, int n, int stride, int penalty) {
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int best = a[0] - penalty;

    for (int offset = 0; offset < stride && offset < n; ++offset) {
        int running = 0;
        int local_best = a[offset] - penalty;

        for (int i = offset; i < n; i += stride) {
            int value = a[i] - penalty;
            if (running > 0) {
                running += value;
            } else {
                running = value;
            }

            if (running > local_best) {
                local_best = running;
            }
        }

        if (local_best > best) {
            best = local_best;
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_strided_segment_score(const int *a, int n, int stride, int penalty)
{
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int offsets_total = (stride < n) ? stride : n;
    const int rows = (n + stride - 1) / stride;
    const int rem = n - (rows - 1) * stride;

    int best = a[0] - penalty;
    const int32_t vinit_s = (int32_t)0x80000000u;

    int phase1_end = offsets_total;
    if (rem < phase1_end) {
        phase1_end = rem;
    }

    for (int phase = 0; phase < 2; ++phase) {
        int off0 = (phase == 0) ? 0 : phase1_end;
        const int off_end = (phase == 0) ? phase1_end : offsets_total;
        const int row_end = (phase == 0) ? rows : (rows - 1);

        while (off0 < off_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(off_end - off0));

            const int32_t *base = (const int32_t *)a;
            vint32m1_t vload = __riscv_vle32_v_i32m1(base + off0, vl);
            vint32m1_t vval = __riscv_vsub_vx_i32m1(vload, penalty, vl);
            vint32m1_t vrunning = vval;
            vint32m1_t vbest = vval;

            for (int t = 1; t < row_end; ++t) {
                ptrdiff_t idx = (ptrdiff_t)t * (ptrdiff_t)stride + (ptrdiff_t)off0;
                vload = __riscv_vle32_v_i32m1(base + idx, vl);
                vval = __riscv_vsub_vx_i32m1(vload, penalty, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vrunning, vval, vl);
                vrunning = __riscv_vmax_vv_i32m1(vsum, vval, vl);
                vbest = __riscv_vmax_vv_i32m1(vbest, vrunning, vl);
            }

            vint32m1_t vred =
                __riscv_vredmax_vs_i32m1_i32m1(vbest, __riscv_vmv_v_x_i32m1(vinit_s, vl), vl);
            int local_best = (int)__riscv_vmv_x_s_i32m1_i32(vred);
            if (local_best > best) {
                best = local_best;
            }

            off0 += (int)vl;
        }
    }

    return best;
}
