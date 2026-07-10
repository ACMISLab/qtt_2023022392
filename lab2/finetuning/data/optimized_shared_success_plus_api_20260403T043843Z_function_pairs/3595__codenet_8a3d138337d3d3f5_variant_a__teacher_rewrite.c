/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3595
 * Dataset record id: teacher::codenet_8a3d138337d3d3f5_variant_a::grounded_direct_v1
 * sample_id: codenet_8a3d138337d3d3f5_variant_a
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
unsigned long mark_stride_outliers(int *data, unsigned char *marked, unsigned long n, int tolerance) {
    if (n == 0) {
        return 0;
    }

    for (unsigned long i = 0; i < n; ++i) {
        marked[i] = 0;
    }

    for (unsigned long i = 1; i < n; i += 2) {
        int anchor = data[i];
        unsigned long step = ((unsigned long)(anchor >= 0 ? anchor : -anchor) % 5UL) + 1UL;
        for (unsigned long j = i + step; j < n; j += (step + 1UL)) {
            int diff = data[j] - anchor;
            if (diff > tolerance || diff < -tolerance) {
                data[j] = (data[j] + anchor) / 2;
                marked[j] = 1;
            }
        }
    }

    unsigned long survivors = 0;
    for (unsigned long i = 0; i < n; ++i) {
        if (!marked[i]) {
            ++survivors;
        }
    }

    return survivors;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long mark_stride_outliers(int *data, unsigned char *marked, unsigned long n, int tolerance)
{
    if (n == 0) {
        return 0;
    }

    for (unsigned long i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(marked + i), vzero, vl);
        i += (unsigned long)vl;
    }

    for (unsigned long i = 1; i < n; i += 2) {
        int anchor = data[i];
        unsigned long step = ((unsigned long)(anchor >= 0 ? anchor : -anchor) % 5UL) + 1UL;
        unsigned long jump = step + 1UL;
        for (unsigned long j = i + step; j < n; j += jump) {
            int diff = data[j] - anchor;
            if (diff > tolerance || diff < -tolerance) {
                data[j] = (data[j] + anchor) / 2;
                marked[j] = 1;
            }
        }
    }

    size_t vl = __riscv_vsetvl_e32m4((size_t)n);
    unsigned long vec_n = (unsigned long)vl * (n / (unsigned long)vl);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0u, vl);
    vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);

    unsigned long i = 0;
    for (; i < vec_n; i += (unsigned long)vl) {
        vuint8m1_t vm = __riscv_vle8_v_u8m1((const uint8_t *)(marked + i), vl);
        vbool8_t mz = __riscv_vmseq_vx_u8m1_b8(vm, 0, vl);
        vuint8m1_t v01 = __riscv_vmerge_vxm_u8m1(vzero8, (uint8_t)1, mz, vl);
        vuint16m2_t w16 = __riscv_vwaddu_vx_u16m2(v01, (uint8_t)0, vl);
        vuint32m4_t w32 = __riscv_vwaddu_vx_u32m4(w16, (uint16_t)0, vl);
        vacc = __riscv_vadd_vv_u32m4(vacc, w32, vl);
    }

    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0u, vl);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero32, vl);
    uint32_t sum0 = 0;
    __riscv_vse32_v_u32m1(&sum0, vsum, 1);

    unsigned long survivors = (unsigned long)sum0;
    for (; i < n; ++i) {
        if (!marked[i]) {
            ++survivors;
        }
    }

    return survivors;
}
