/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2252
 * Dataset record id: teacher::codenet_515ac665644a4735_variant_a::grounded_direct_v1
 * sample_id: codenet_515ac665644a4735_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_fp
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
double stride_masked_energy(const double *signal, int n, int max_stride, double floor, int *active, double *stride_energy)
{
    if (n <= 0) {
        return 0.0;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1;
        stride_energy[i] = 0.0;
    }
    active[0] = 0;
    if (n > 1) {
        active[1] = 0;
    }

    int rt = max_stride;
    if (rt > n - 1) {
        rt = n - 1;
    }

    for (int divide = 2; divide <= rt; ++divide) {
        if (active[divide] == 0) {
            continue;
        }

        double energy = 0.0;
        int survivors = 0;
        for (int i = divide; i < n; i += divide) {
            double v = *(signal + i);
            if (v <= floor) {
                active[i] = 0;
            } else {
                energy += v * v;
                survivors++;
            }
        }

        stride_energy[divide] = energy;
        if (survivors == 0) {
            active[divide] = 0;
        }
    }

    double total = 0.0;
    for (int i = 2; i < n; ++i) {
        if (active[i] != 0) {
            total += *(signal + i) + 0.01 * stride_energy[i];
        } else if ((i & 1) == 0) {
            total -= 0.1 * signal[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double stride_masked_energy(const double *signal, int n, int max_stride, double floor, int *active, double *stride_energy)
{
    if (n <= 0) {
        return 0.0;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1;
        stride_energy[i] = 0.0;
    }
    active[0] = 0;
    if (n > 1) {
        active[1] = 0;
    }

    int rt = max_stride;
    if (rt > n - 1) {
        rt = n - 1;
    }

    for (int divide = 2; divide <= rt; ++divide) {
        if (active[divide] == 0) {
            continue;
        }

        double energy = 0.0;
        int survivors = 0;
        for (int i = divide; i < n; i += divide) {
            double v = *(signal + i);
            if (v <= floor) {
                active[i] = 0;
            } else {
                energy += v * v;
                survivors++;
            }
        }

        stride_energy[divide] = energy;
        if (survivors == 0) {
            active[divide] = 0;
        }
    }

    if (n <= 2) {
        return 0.0;
    }

    const double k_se_scale = 0.01;
    const double k_even_inactive_scale = -0.1;

    int i = 2;
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)(n - i));
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    while (i + (int)vlmax <= n) {
        vfloat64m2_t vsig = __riscv_vle64_v_f64m2(signal + i, vlmax);
        vfloat64m2_t vse = __riscv_vle64_v_f64m2(stride_energy + i, vlmax);
        vint32m1_t vact = __riscv_vle32_v_i32m1(active + i, vlmax);

        vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vact, 0, vlmax);
        vbool32_t m_inactive = __riscv_vmseq_vx_i32m1_b32(vact, 0, vlmax);

        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vlmax);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vidx, 1u, vlmax);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vlmax);
        vbool32_t m_inactive_even = __riscv_vmand_mm_b32(m_inactive, m_even, vlmax);

        vfloat64m2_t vadd =
            __riscv_vfadd_vv_f64m2(vsig, __riscv_vfmul_vf_f64m2(vse, k_se_scale, vlmax), vlmax);
        vfloat64m2_t vneg = __riscv_vfmul_vf_f64m2(vsig, k_even_inactive_scale, vlmax);

        vacc = __riscv_vfadd_vv_f64m2_m(m_active, vacc, vadd, vlmax);
        vacc = __riscv_vfadd_vv_f64m2_m(m_inactive_even, vacc, vneg, vlmax);

        i += (int)vlmax;
    }

    int rem = n - i;
    if (rem > 0) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)rem);
        vfloat64m2_t vsig = __riscv_vle64_v_f64m2(signal + i, vl);
        vfloat64m2_t vse = __riscv_vle64_v_f64m2(stride_energy + i, vl);
        vint32m1_t vact = __riscv_vle32_v_i32m1(active + i, vl);

        vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vact, 0, vl);
        vbool32_t m_inactive = __riscv_vmseq_vx_i32m1_b32(vact, 0, vl);

        vuint32m1_t vidt = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vidt, (uint32_t)i, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);
        vbool32_t m_inactive_even = __riscv_vmand_mm_b32(m_inactive, m_even, vl);

        vfloat64m2_t vadd = __riscv_vfadd_vv_f64m2(vsig, __riscv_vfmul_vf_f64m2(vse, k_se_scale, vl), vl);
        vfloat64m2_t vneg = __riscv_vfmul_vf_f64m2(vsig, k_even_inactive_scale, vl);

        vacc = __riscv_vfadd_vv_f64m2_m(m_active, vacc, vadd, vl);
        vacc = __riscv_vfadd_vv_f64m2_m(m_inactive_even, vacc, vneg, vl);
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
