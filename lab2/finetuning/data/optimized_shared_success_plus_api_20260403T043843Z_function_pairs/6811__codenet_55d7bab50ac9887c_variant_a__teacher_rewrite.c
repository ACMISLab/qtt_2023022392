/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6811
 * Dataset record id: teacher::codenet_55d7bab50ac9887c_variant_a::grounded_direct_v1
 * sample_id: codenet_55d7bab50ac9887c_variant_a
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
long long max_strided_conditional_gain(const int *a, int size, int stride, int trigger, int penalty)
{
    if (a == 0 || size <= 0 || stride <= 0) {
        return 0;
    }

    long long best = -(1LL << 60);

    for (int base = 0; base < stride && base < size; ++base) {
        long long run = 0;

        for (int i = base; i < size; i += stride) {
            int v = *(a + i);

            if (v >= trigger) {
                run += (long long)(v - trigger);
            } else {
                run -= (long long)(trigger - v + penalty);
            }

            if (run > best) {
                best = run;
            }

            if (run < 0) {
                run = 0;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_strided_conditional_gain(const int *a, int size, int stride, int trigger, int penalty)
{
    if (a == 0 || size <= 0 || stride <= 0) {
        return 0;
    }

    long long best = -(1LL << 60);
    int base_limit = stride < size ? stride : size;

    for (int base_block = 0; base_block < base_limit;) {
        const unsigned long vl_full = __riscv_vsetvl_e64m2((unsigned long)(base_limit - base_block));
        const vint64m2_t vneg_inf = __riscv_vmv_v_x_i64m2(-(1LL << 60), vl_full);
        vint64m2_t vrun = __riscv_vmv_v_x_i64m2(0, vl_full);
        vint64m2_t vbest = vneg_inf;

        for (int step = 0;; ++step) {
            const int start = base_block + step * stride;
            if (start >= size) {
                break;
            }

            int active = size - start;
            if (active > (int)vl_full) {
                active = (int)vl_full;
            }
            const unsigned long vl = __riscv_vsetvl_e64m2((unsigned long)active);

            const vint32m1_t v32 = __riscv_vle32_v_i32m1(&a[start], vl);
            const vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v32, trigger, vl);
            const vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);

            vint64m2_t vdelta = __riscv_vsub_vx_i64m2(v64, (long long)trigger, vl);
            if (penalty != 0) {
                const vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
                const vint64m2_t vpen = __riscv_vmerge_vxm_i64m2(vzero, (long long)penalty, mlt, vl);
                vdelta = __riscv_vsub_vv_i64m2(vdelta, vpen, vl);
            }

            vrun = __riscv_vadd_vv_i64m2(vrun, vdelta, vl);
            vbest = __riscv_vmax_vv_i64m2(vbest, vrun, vl);
            vrun = __riscv_vmax_vx_i64m2(vrun, 0, vl);
        }

        const unsigned long vl1 = __riscv_vsetvl_e64m1(1);
        const vint64m1_t vinit = __riscv_vmv_v_x_i64m1(-(1LL << 60), vl1);
        const vint64m1_t vred = __riscv_vredmax_vs_i64m2_i64m1(vbest, vinit, vl_full);
        long block_best = 0;
        __riscv_vse64_v_i64m1(&block_best, vred, vl1);
        if ((long long)block_best > best) {
            best = (long long)block_best;
        }

        base_block += (int)vl_full;
    }

    return best;
}
