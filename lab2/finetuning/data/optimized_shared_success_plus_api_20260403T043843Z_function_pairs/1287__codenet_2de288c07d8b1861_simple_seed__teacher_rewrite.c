/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1287
 * Dataset record id: teacher::codenet_2de288c07d8b1861_simple_seed::grounded_direct_v1
 * sample_id: codenet_2de288c07d8b1861_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int solve(const int *restrict taxX, const int *restrict taxY, int S) {
    int maximum = 0;
    for (int i = 1; i < S; ++i) {
        const int xi = taxX[i];
        const int yi = taxY[i];
        for (int j = i; j < S; ++j) {
            const int candidate = yi + taxY[j];
            const int better = (xi + taxX[j] == S) && (candidate > maximum);
            maximum = better ? candidate : maximum;
        }
    }
    return maximum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *restrict taxX, const int *restrict taxY, int S)
{
    int maximum = 0;

    for (int i = 1; i < S; ++i) {
        const int32_t xi = (int32_t)taxX[i];
        const int32_t yi = (int32_t)taxY[i];

        int len = S - i;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vmax = vzero;

        for (int j = i; j < S; j += (int)vlmax) {
            int remaining = S - j;
            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)remaining, vlmax);

            vint32m1_t vxj = __riscv_vlse32_v_i32m1_m(m_active, (const int32_t *)(taxX + j), (ptrdiff_t)sizeof(int), vlmax);
            vint32m1_t vyj = __riscv_vlse32_v_i32m1_m(m_active, (const int32_t *)(taxY + j), (ptrdiff_t)sizeof(int), vlmax);

            vint32m1_t sumx = __riscv_vadd_vx_i32m1(vxj, xi, vlmax);
            vint32m1_t sumy = __riscv_vadd_vx_i32m1(vyj, yi, vlmax);

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(sumx, (int32_t)S, vlmax);
            vbool32_t m_match = __riscv_vmand_mm_b32(m_active, m_eq, vlmax);

            vint32m1_t cand = __riscv_vmerge_vvm_i32m1(vzero, sumy, m_match, vlmax);
            vmax = __riscv_vmax_vv_i32m1(vmax, cand, vlmax);
        }

        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vzero, vlmax);
        int local_max = __riscv_vmv_x_s_i32m1_i32(vred);
        if (local_max > maximum) {
            maximum = local_max;
        }
    }

    return maximum;
}
