/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2829
 * Dataset record id: teacher::codenet_67e177b680994bec_variant_a::grounded_direct_v1
 * sample_id: codenet_67e177b680994bec_variant_a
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
long long build_phi_weighted_sum(int limit, int *phi, const int *signal, int stride) {
    if (phi == 0 || limit <= 1) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < limit; ++i) {
        phi[i] = i;
    }

    for (int p = 2; p < limit; ++p) {
        if (phi[p] == p) {
            phi[p] = p - 1;
            for (int k = p + p; k < limit; k += p) {
                phi[k] -= phi[k] / p;
            }
        }
    }

    long long total = 0;
    if (signal != 0) {
        for (int i = 1; i < limit; ++i) {
            int x = signal[i * stride];
            if (x > 0) {
                total += (long long)phi[i] * x;
            } else {
                total -= phi[i];
            }
        }
    } else {
        for (int i = 1; i < limit; ++i) {
            if ((i & 1) == 0) {
                total += phi[i];
            } else {
                total -= phi[i] / 2;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_phi_weighted_sum(int limit, int *phi, const int *signal, int stride)
{
    if (phi == 0 || limit <= 1) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < limit; ++i) {
        phi[i] = i;
    }

    for (int p = 2; p < limit; ++p) {
        if (phi[p] == p) {
            phi[p] = p - 1;
            for (int k = p + p; k < limit; k += p) {
                phi[k] -= phi[k] / p;
            }
        }
    }

    long long total = 0;

    if (signal != 0) {
        const ptrdiff_t sstride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const size_t vlmax = __riscv_vsetvl_e64m2((size_t)(limit - 1));
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int i = 1; i < limit; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
            vint32m1_t vphi = __riscv_vle32_v_i32m1(phi + i, vl);
            vint32m1_t vx = __riscv_vlse32_v_i32m1(signal + (ptrdiff_t)i * stride, sstride, vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vx, 0, vl);
            vbool32_t mnonpos = __riscv_vmsle_vx_i32m1_b32(vx, 0, vl);

            vacc = __riscv_vwmacc_vv_i64m2_m(mpos, vacc, vphi, vx, vl);
            vacc = __riscv_vwmacc_vx_i64m2_m(mnonpos, vacc, -1, vphi, vl);

            i += (int)vl;
        }

        const vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        (void)__riscv_vsetvl_e64m2((size_t)(limit - 1));
        const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
        int64_t lane0[1];
        __riscv_vse64_v_i64m1(lane0, vsum, 1);
        total = lane0[0];
    } else {
        const size_t vlmax = __riscv_vsetvl_e64m2((size_t)(limit - 1));
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int i = 1; i < limit; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
            vint32m1_t vphi = __riscv_vle32_v_i32m1(phi + i, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vidx, 1, vl);
            vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vlsb, 0, vl);
            vbool32_t modd = __riscv_vmseq_vx_u32m1_b32(vlsb, 1, vl);
            vint32m1_t vphi_half = __riscv_vsra_vx_i32m1(vphi, 1, vl);

            vacc = __riscv_vwmacc_vx_i64m2_m(meven, vacc, 1, vphi, vl);
            vacc = __riscv_vwmacc_vx_i64m2_m(modd, vacc, -1, vphi_half, vl);

            i += (int)vl;
        }

        const vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        (void)__riscv_vsetvl_e64m2((size_t)(limit - 1));
        const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
        int64_t lane0[1];
        __riscv_vse64_v_i64m1(lane0, vsum, 1);
        total = lane0[0];
    }

    return total;
}
