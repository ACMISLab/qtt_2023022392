/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2916
 * Dataset record id: teacher::codenet_6bb975102e5f5d6f_variant_a::grounded_direct_v1
 * sample_id: codenet_6bb975102e5f5d6f_variant_a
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
long long evolve_strided_balance(const int *changes, int n, int stride, long long principal, int rate_bp) {
    long long penalty_sum = 0;
    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        int delta = changes[i * stride];
        principal += delta;

        if (delta < 0) {
            penalty_sum += (-(long long)delta) / 20;
        }

        if (principal > 0) {
            principal += (principal * rate_bp) / 10000;
            long long rem = principal % 1000;
            if (rem != 0) {
                principal += (1000 - rem);
            }
        } else if (principal < 0) {
            long long rem = principal % 500;
            if (rem != 0) {
                principal -= (500 + rem);
            }
        }
    }

    return principal + penalty_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long evolve_strided_balance(const int *changes, int n, int stride, long long principal, int rate_bp)
{
    if (stride < 1) {
        stride = 1;
    }

    long long penalty_sum = 0;
    if (n > 0) {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const int *p = changes;
        int remaining = n;

        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        const size_t vlmax = vl;
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (remaining > 0) {
            vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vdelta = __riscv_vlse32_v_i32m1(p, byte_stride, vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vl);
            vint64m2_t vdelta64 = __riscv_vsext_vf2_i64m2(vdelta, vl);
            vint64m2_t vabs = __riscv_vneg_v_i64m2(vdelta64, vl);
            vabs = __riscv_vmerge_vxm_i64m2(vabs, 0, mneg, vl);

            vint64m2_t vq = __riscv_vdiv_vx_i64m2(vabs, 20, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vq, vl);

            p += (ptrdiff_t)vl * (ptrdiff_t)stride;
            remaining -= (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        int64_t red0 = 0;
        __riscv_vse64_v_i64m1(&red0, vred, 1);
        penalty_sum = (long long)red0;
    }

    const long long rate_bp_ll = (long long)rate_bp;
    for (int i = 0; i < n; ++i) {
        int delta = changes[i * stride];
        principal += (long long)delta;

        if (principal > 0) {
            principal += (principal * rate_bp_ll) / 10000;
            long long rem = principal % 1000;
            if (rem != 0) {
                principal += (1000 - rem);
            }
        } else if (principal < 0) {
            long long rem = principal % 500;
            if (rem != 0) {
                principal -= (500 + rem);
            }
        }
    }

    return principal + penalty_sum;
}
