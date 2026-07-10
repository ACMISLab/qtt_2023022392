/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6560
 * Dataset record id: teacher::codenet_20e76c6dcfc89232_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_20e76c6dcfc89232_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int periodic_dominance_filter(const int *values, int n, unsigned char *active, long long *score) {
    if (score) {
        *score = 0;
    }
    if (values == 0 || active == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1;
    }

    long long acc = 0;
    int removed = 0;

    for (int i = 1; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int pivot = values[i];
        int step = i + 1;
        acc += (long long)pivot * step;

        for (int j = i + step; j < n; j += step) {
            if (!active[j]) {
                continue;
            }
            if (values[j] <= pivot) {
                active[j] = 0;
                ++removed;
            } else {
                acc -= values[j];
            }
        }
    }

    for (int i = 0; i < n; i += 3) {
        if (active[i]) {
            acc += values[i];
        }
    }

    if (score) {
        *score = acc;
    }
    return n - removed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int periodic_dominance_filter(const int *values, int n, unsigned char *active, long long *score)
{
    if (score) {
        *score = 0;
    }
    if (values == 0 || active == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1;
    }

    long long acc = 0;
    int removed = 0;

    for (int i = 1; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int pivot = values[i];
        int step = i + 1;
        acc += (long long)pivot * (long long)step;

        int j = i + step;
        if (j < n) {
            int elements = ((n - 1 - j) / step) + 1;
            const ptrdiff_t val_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
            const ptrdiff_t act_stride = (ptrdiff_t)step;

            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)elements);
            vint64m2_t vsub = __riscv_vmv_v_x_i64m2(0, vlmax);
            vint64m2_t vrem = __riscv_vmv_v_x_i64m2(0, vlmax);

            int remaining = elements;
            while (remaining > 0) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                const vint32m1_t vvals =
                    __riscv_vlse32_v_i32m1((const int32_t *)(values + j), val_stride, vl);
                const vuint8mf4_t vact =
                    __riscv_vlse8_v_u8mf4((const uint8_t *)(active + j), act_stride, vl);

                const vbool32_t m_active = __riscv_vmsne_vx_u8mf4_b32(vact, 0, vl);
                const vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vvals, pivot, vl);
                const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vvals, pivot, vl);

                const vbool32_t m_remove = __riscv_vmand_mm_b32(m_active, m_le, vl);
                const vbool32_t m_sub = __riscv_vmand_mm_b32(m_active, m_gt, vl);

                const vuint8mf4_t vnew_act = __riscv_vmerge_vxm_u8mf4(vact, 0, m_remove, vl);
                __riscv_vsse8_v_u8mf4((uint8_t *)(active + j), act_stride, vnew_act, vl);

                const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                const vint32m1_t vsubterm = __riscv_vmerge_vvm_i32m1(vzero, vvals, m_sub, vl);
                vsub = __riscv_vadd_vv_i64m2(vsub, __riscv_vwadd_vx_i64m2(vsubterm, 0, vl), vl);

                const vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, m_remove, vl);
                vrem = __riscv_vadd_vv_i64m2(vrem, __riscv_vwadd_vx_i64m2(vone, 0, vl), vl);

                j += (int)vl * step;
                remaining -= (int)vl;
            }

            __riscv_vsetvl_e64m2(vlmax);
            const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
            acc -= __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vsub, vzero64, vlmax));
            removed += (int)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vrem, vzero64, vlmax));
        }
    }

    if (n > 0) {
        int count3 = (n + 2) / 3;
        const ptrdiff_t val_stride3 = (ptrdiff_t)3 * (ptrdiff_t)sizeof(int32_t);
        const ptrdiff_t act_stride3 = (ptrdiff_t)3;

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count3);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = 0;
        int remaining = count3;
        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            const vint32m1_t vvals =
                __riscv_vlse32_v_i32m1((const int32_t *)(values + i), val_stride3, vl);
            const vuint8mf4_t vact =
                __riscv_vlse8_v_u8mf4((const uint8_t *)(active + i), act_stride3, vl);
            const vbool32_t m_active = __riscv_vmsne_vx_u8mf4_b32(vact, 0, vl);

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vvals, m_active, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vsel, 0, vl), vl);

            i += (int)vl * 3;
            remaining -= (int)vl;
        }

        __riscv_vsetvl_e64m2(vlmax);
        const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
        acc += __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax));
    }

    if (score) {
        *score = acc;
    }
    return n - removed;
}
