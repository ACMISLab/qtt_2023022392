/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0337
 * Dataset record id: teacher::codenet_03cf6c1912c3690f_variant_a::grounded_direct_v1
 * sample_id: codenet_03cf6c1912c3690f_variant_a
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
int stride_filter_reduce(const int *values, int n, int step, int threshold, unsigned char *alive) {
    if (values == 0 || alive == 0 || n <= 0) {
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }

    for (int i = 0; i < n; ++i) {
        alive[i] = (values[i] >= threshold) ? 1u : 0u;
    }

    for (int i = 0; i < n; ++i) {
        if (!alive[i]) {
            continue;
        }

        int pivot = values[i];
        if (pivot == 0) {
            continue;
        }

        for (int j = i + step; j < n; j += step) {
            if (alive[j] && values[j] > pivot && (values[j] % pivot == 0)) {
                alive[j] = 0u;
            }
        }
    }

    int sum = 0;
    for (int i = 0; i < n; ++i) {
        if (alive[i]) {
            sum += values[i];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_filter_reduce(const int *values, int n, int step, int threshold, unsigned char *alive)
{
    if (values == 0 || alive == 0 || n <= 0) {
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vvals, threshold, vl);
        vuint8mf4_t v0_8 = __riscv_vmv_v_x_u8mf4(0u, vl);
        vuint8mf4_t v1_8 = __riscv_vmv_v_x_u8mf4(1u, vl);
        vuint8mf4_t vmask8 = __riscv_vmerge_vvm_u8mf4(v0_8, v1_8, m_ge, vl);
        __riscv_vse8_v_u8mf4((uint8_t *)(alive + i), vmask8, vl);
        i += (int)vl;
    }

    long byte_stride = (long)step * (long)sizeof(int);
    for (int i = 0; i < n; ++i) {
        if (!alive[i]) {
            continue;
        }

        int pivot = values[i];
        if (pivot == 0) {
            continue;
        }

        int start = i + step;
        if (start >= n) {
            continue;
        }

        int count = ((n - 1 - start) / step) + 1;
        for (int k = 0; k < count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            vint32m1_t vvals = __riscv_vlse32_v_i32m1(values + start + k * step, byte_stride, vl);
            int lane_vals[vl];
            __riscv_vse32_v_i32m1(lane_vals, vvals, vl);

            for (size_t lane = 0; lane < vl; ++lane) {
                int j = start + (k + (int)lane * 1) * step;
                int v = lane_vals[lane];
                if (alive[j] && v > pivot && (v % pivot == 0)) {
                    alive[j] = 0u;
                }
            }
            k += (int)vl;
        }
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    for (int i = 0; i < n; i += (int)vlmax) {
        const size_t remaining = (size_t)(n - i);
        const vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vint32m1_t vvals =
            __riscv_vle32_v_i32m1_m(m_act, (const int32_t *)(values + i), vlmax);
        vuint8mf4_t valive =
            __riscv_vle8_v_u8mf4_m(m_act, (const uint8_t *)(alive + i), vlmax);
        vbool32_t m_alive = __riscv_vmsne_vx_u8mf4_b32(valive, 0u, vlmax);
        vbool32_t m = __riscv_vmand_mm_b32(m_act, m_alive, vlmax);

        vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vvals, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, vred, 1);
    return (int)sum;
}
