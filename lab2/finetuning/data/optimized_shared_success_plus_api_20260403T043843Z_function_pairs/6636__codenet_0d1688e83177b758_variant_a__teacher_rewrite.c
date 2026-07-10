/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6636
 * Dataset record id: teacher::codenet_0d1688e83177b758_variant_a::grounded_direct_v1
 * sample_id: codenet_0d1688e83177b758_variant_a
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
int count_prefix_budgeted(const int *cost, int n, int budget, int stride, int *used_budget) {
    if (used_budget) {
        *used_budget = 0;
    }
    if (cost == 0 || n <= 0 || stride <= 0 || budget <= 0) {
        return 0;
    }

    int count = 0;
    int spent = 0;

    for (int i = 0; i < n; i += stride) {
        int v = *(cost + i);
        if (v < 0) {
            continue;
        }
        if (spent + v <= budget) {
            spent += v;
            count += 1;
        } else {
            break;
        }
    }

    if (used_budget) {
        *used_budget = spent;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_prefix_budgeted(const int *cost, int n, int budget, int stride, int *used_budget)
{
    if (used_budget) {
        *used_budget = 0;
    }
    if (cost == 0 || n <= 0 || stride <= 0 || budget <= 0) {
        return 0;
    }

    int count = 0;
    int spent = 0;
    int steps = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int idx = 0; idx < steps;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - idx));
        const int *base = cost + (ptrdiff_t)idx * (ptrdiff_t)stride;

        vint32m1_t vc = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t mpos = __riscv_vmsge_vx_i32m1_b32(vc, 0, vl);
        vint32m1_t vpos = __riscv_vmax_vx_i32m1(vc, 0, vl);
        unsigned long cn = __riscv_vcpop_m_b32(mpos, vl);

        size_t vl64 = __riscv_vsetvl_e64m2(vl);
        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vpos, vl64);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl64);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(v64, vzero, vl64);

        int64_t chunk_sum = 0;
        (void)__riscv_vsetvl_e64m1(1);
        __riscv_vse64_v_i64m1(&chunk_sum, vsum, 1);

        if ((long long)spent + (long long)chunk_sum <= (long long)budget) {
            spent += (int)chunk_sum;
            count += (int)cn;
            idx += (int)vl;
            continue;
        }

        for (size_t lane = 0; lane < vl; ++lane) {
            int v = base[(ptrdiff_t)lane * (ptrdiff_t)stride];
            if (v < 0) {
                continue;
            }
            if (spent + v <= budget) {
                spent += v;
                count += 1;
            } else {
                idx = steps;
                break;
            }
        }
        break;
    }

    if (used_budget) {
        *used_budget = spent;
    }
    return count;
}
