/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6525
 * Dataset record id: teacher::codenet_1d0b422ef82aa2b7_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1d0b422ef82aa2b7_variant_a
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
long long reduce_strided_signal(const int *x, int n, int step, int limit, int *trace) {
    long long sum = 0;
    int idx;
    int bound;
    int y;

    if (x == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    bound = limit;
    if (bound > n - 1) {
        bound = n - 1;
    }
    if (bound - step < step) {
        return 0;
    }

    idx = step;
    y = x[idx] - x[idx - step];

    while (idx <= bound - step) {
        if (y >= 0) {
            sum += (long long)y * step;
            if (trace != 0) {
                trace[idx] = y;
            }
        } else {
            sum += (long long)(-y);
            if (trace != 0) {
                trace[idx] = 0;
            }
        }

        idx += step;
        if (idx <= bound - step) {
            y = x[idx] - x[idx - step];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_signal(const int *x, int n, int step, int limit, int *trace)
{
    if (x == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    int bound = limit;
    if (bound > n - 1) {
        bound = n - 1;
    }
    if (bound - step < step) {
        return 0;
    }

    int idx = step;
    int last = bound - step;
    int iters_total = ((last - idx) / step) + 1;

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)iters_total);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0LL, vlmax);

    while (idx <= last) {
        int remaining = ((last - idx) / step) + 1;
        size_t vl = __riscv_vsetvl_e32mf2((size_t)remaining);

        const int *curp = x + idx;
        const int *prevp = x + (idx - step);
        vint32mf2_t vcur = __riscv_vlse32_v_i32mf2((const int32_t *)curp, byte_stride, vl);
        vint32mf2_t vprev = __riscv_vlse32_v_i32mf2((const int32_t *)prevp, byte_stride, vl);
        vint32mf2_t vy = __riscv_vsub_vv_i32mf2(vcur, vprev, vl);

        vbool64_t m_pos = __riscv_vmsge_vx_i32mf2_b64(vy, 0, vl);
        vint64m1_t vy64 = __riscv_vwcvt_x_x_v_i64m1(vy, vl);
        vint64m1_t vpos = __riscv_vmul_vx_i64m1(vy64, (long long)step, vl);
        vint64m1_t vneg = __riscv_vneg_v_i64m1(vy64, vl);
        vint64m1_t vcontrib = __riscv_vmerge_vvm_i64m1(vneg, vpos, m_pos, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, vcontrib, vl);

        if (trace != 0) {
            vint32mf2_t vzero = __riscv_vmv_v_x_i32mf2(0, vl);
            vint32mf2_t vout = __riscv_vmerge_vvm_i32mf2(vzero, vy, m_pos, vl);
            __riscv_vsse32_v_i32mf2((int32_t *)(trace + idx), byte_stride, vout, vl);
        }

        idx += (int)vl * step;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0LL, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero64, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}
