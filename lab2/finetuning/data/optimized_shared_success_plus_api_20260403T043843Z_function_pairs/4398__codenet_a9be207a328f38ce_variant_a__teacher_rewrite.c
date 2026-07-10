/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4398
 * Dataset record id: teacher::codenet_a9be207a328f38ce_variant_a::grounded_direct_v1
 * sample_id: codenet_a9be207a328f38ce_variant_a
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
int prune_and_reduce_strided(const int *values, int n, int base_stride, int *active, long long *total) {
    if (!values || !active || !total || n <= 0) {
        return 0;
    }

    if (base_stride <= 0) {
        base_stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1;
    }
    active[0] = 0;

    for (int i = 1; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int r = values[i] % 4;
        if (r < 0) {
            r += 4;
        }
        int stride = base_stride + r;

        for (int j = i + stride; j < n; j += stride) {
            if (values[j] <= values[i]) {
                active[j] = 0;
            }
        }
    }

    long long acc = 0;
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (active[i]) {
            acc += (long long)values[i];
            ++kept;
        } else if (i % base_stride == 0) {
            acc -= (long long)(values[i] / 2);
        }
    }

    *total = acc;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_and_reduce_strided(const int *values, int n, int base_stride, int *active, long long *total)
{
    if (!values || !active || !total || n <= 0) {
        return 0;
    }

    if (base_stride <= 0) {
        base_stride = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(active + i), vone, vl);
        i += (int)vl;
    }
    active[0] = 0;

    for (int i = 1; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        const int pivot = values[i];
        int r = pivot % 4;
        if (r < 0) {
            r += 4;
        }
        int stride = base_stride + r;

        int j = i + stride;
        if (j < n) {
            const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
            int remaining = n - j;
            int count = (remaining + stride - 1) / stride;

            int processed = 0;
            while (processed < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
                const int32_t *vbase = (const int32_t *)(values + j);
                int32_t *abase = (int32_t *)(active + j);
                vint32m1_t vvals = __riscv_vlse32_v_i32m1(vbase, byte_stride, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vvals, pivot, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1_m(m_le, abase, byte_stride, vzero, vl);
                processed += (int)vl;
                j += (int)vl * stride;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    int kept = 0;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vact = __riscv_vle32_v_i32m1((const int32_t *)(active + i), vl);
        vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
        vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vact, 0, vl);
        kept += (int)__riscv_vcpop_m_b32(m_active, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero32, vvals, m_active, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vsel, 0, vl), vl);
        i += (int)vl;
    }

    long long penalty_total = 0;
    if (base_stride > 0) {
        int count = (n + base_stride - 1) / base_stride;
        ptrdiff_t byte_stride = (ptrdiff_t)base_stride * (ptrdiff_t)sizeof(int32_t);
        vint64m2_t vpen = __riscv_vmv_v_x_i64m2(0, vlmax);

        int processed = 0;
        while (processed < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
            int idx = processed * base_stride;
            vint32m1_t vact = __riscv_vlse32_v_i32m1((const int32_t *)(active + idx), byte_stride, vl);
            vint32m1_t vvals = __riscv_vlse32_v_i32m1((const int32_t *)(values + idx), byte_stride, vl);
            vbool32_t m_inactive = __riscv_vmseq_vx_i32m1_b32(vact, 0, vl);
            vint32m1_t vhalf = __riscv_vdiv_vx_i32m1(vvals, 2, vl);
            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero32, vhalf, m_inactive, vl);
            vpen = __riscv_vadd_vv_i64m2(vpen, __riscv_vwadd_vx_i64m2(vsel, 0, vl), vl);
            processed += (int)vl;
        }

        __riscv_vsetvl_e64m2(vlmax);
        penalty_total =
            (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vpen, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax));
    }

    __riscv_vsetvl_e64m2(vlmax);
    long long sum_total =
        (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax));

    *total = sum_total - penalty_total;
    return kept;
}
