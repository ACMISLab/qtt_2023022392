/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3093
 * Dataset record id: teacher::codenet_74c9d7b99a9986da_variant_a::grounded_direct_v1
 * sample_id: codenet_74c9d7b99a9986da_variant_a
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
long long fold_multiplicative_bands(int *signal, unsigned char *visited, int n, int stride_hint) {
    if (!signal || !visited || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        visited[i] = 0;
    }

    if (n > 1) {
        visited[0] = 1;
    }

    for (int r = 1; r < n; ++r) {
        if (visited[r]) {
            continue;
        }

        int step = r + (stride_hint > 0 ? (stride_hint % (r + 1)) : 0);
        if (step <= 0) {
            step = r;
        }

        int base = signal[r];
        for (int c = r + step; c < n; c += step) {
            int *pc = signal + c;
            if (*pc > base) {
                *pc -= base;
            } else {
                *pc = base - *pc;
            }
            visited[c] = 1;
        }
    }

    long long acc = 0;
    for (int i = 0; i < n; ++i) {
        if ((i % 3) == 0 || !visited[i]) {
            acc += signal[i];
        } else {
            acc -= signal[i] / 2;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long fold_multiplicative_bands(int *signal, unsigned char *visited, int n, int stride_hint)
{
    if (!signal || !visited || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(visited + i, vz, vl);
        i += (int)vl;
    }

    if (n > 1) {
        visited[0] = 1;
    }

    for (int r = 1; r < n; ++r) {
        if (visited[r]) {
            continue;
        }

        int step = r + (stride_hint > 0 ? (stride_hint % (r + 1)) : 0);
        if (step <= 0) {
            step = r;
        }

        int base = signal[r];
        int c = r + step;
        if (c < n) {
            size_t remaining = (size_t)((n - 1 - c) / step + 1);
            ptrdiff_t stride32 = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
            ptrdiff_t stride8 = (ptrdiff_t)step;
            int32_t *ps = (int32_t *)(signal + c);
            uint8_t *pv = (uint8_t *)(visited + c);
            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)ps, stride32, vl);

                vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(v, base, vl);
                vint32m1_t vsub = __riscv_vsub_vx_i32m1(v, base, vl);
                vint32m1_t vrsub = __riscv_vrsub_vx_i32m1(v, base, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vrsub, vsub, mgt, vl);

                __riscv_vsse32_v_i32m1(ps, stride32, vout, vl);
                vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
                __riscv_vsse8_v_u8m1(pv, stride8, vone, vl);

                ps += (ptrdiff_t)vl * (ptrdiff_t)step;
                pv += (ptrdiff_t)vl * (ptrdiff_t)step;
                remaining -= vl;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vsig = __riscv_vle32_v_i32m1((const int32_t *)(signal + i), vl);
        vuint8mf4_t vvis = __riscv_vle8_v_u8mf4((const uint8_t *)(visited + i), vl);

        vbool32_t munvis = __riscv_vmseq_vx_u8mf4_b32(vvis, 0, vl);

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vidx = __riscv_vadd_vx_u32m1(vidx, (uint32_t)i, vl);
        vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vidx, 3, vl);
        vbool32_t mmod0 = __riscv_vmseq_vx_u32m1_b32(vmod, 0, vl);

        vbool32_t madd = __riscv_vmor_mm_b32(munvis, mmod0, vl);

        vint32m1_t vshift = __riscv_vsra_vx_i32m1(vsig, 1, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vsig, 0, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vsig, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);
        vbool32_t madj = __riscv_vmand_mm_b32(mneg, modd, vl);
        vint32m1_t vcorr =
            __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, madj, vl);
        vint32m1_t vhalf = __riscv_vadd_vv_i32m1(vshift, vcorr, vl);
        vint32m1_t vneg_half = __riscv_vneg_v_i32m1(vhalf, vl);

        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg_half, vsig, madd, vl);
        vint64m2_t vcontrib64 = __riscv_vsext_vf2_i64m2(vcontrib, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vl);

        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t out[1];
    __riscv_vse64_v_i64m1(out, vred, 1);
    return (long long)out[0];
}
