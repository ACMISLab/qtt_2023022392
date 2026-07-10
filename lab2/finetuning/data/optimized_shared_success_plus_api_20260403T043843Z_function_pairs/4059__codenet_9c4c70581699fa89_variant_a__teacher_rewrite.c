/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4059
 * Dataset record id: teacher::codenet_9c4c70581699fa89_variant_a::grounded_direct_v1
 * sample_id: codenet_9c4c70581699fa89_variant_a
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
int prune_strided_candidates(const int *data, int n, int stride, int cutoff, int *active, long long *active_sum) {
    if (!data || !active || n <= 0 || stride <= 0) {
        if (active_sum) {
            *active_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = data[i * stride];
        active[i] = (v >= cutoff) ? 1 : 0;
    }

    for (int i = 1; i < n; ++i) {
        if (!active[i]) {
            continue;
        }
        int pivot = data[i * stride];
        int step = i + 1;
        for (int j = i + step; j < n; j += step) {
            int cur = data[j * stride];
            if (cur <= pivot || ((cur - pivot) % step) == 0) {
                active[j] = 0;
            }
        }
    }

    long long sum = 0;
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (active[i]) {
            int v = data[i * stride];
            if (v > cutoff + i) {
                sum += v;
                ++kept;
            } else {
                active[i] = 0;
            }
        }
    }

    if (active_sum) {
        *active_sum = sum;
    }
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_strided_candidates(const int *data, int n, int stride, int cutoff, int *active, long long *active_sum)
{
    if (!data || !active || n <= 0 || stride <= 0) {
        if (active_sum) {
            *active_sum = 0;
        }
        return 0;
    }

    const ptrdiff_t data_bstride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vdata =
            __riscv_vlse32_v_i32m1((const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride), data_bstride, vl);
        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vdata, cutoff, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vactive = __riscv_vmerge_vxm_i32m1(vzero, 1, m_ge, vl);
        __riscv_vse32_v_i32m1((int32_t *)(active + i), vactive, vl);
        i += (int)vl;
    }

    for (int i = 1; i < n; ++i) {
        if (!active[i]) {
            continue;
        }
        int pivot = data[(ptrdiff_t)i * (ptrdiff_t)stride];
        int step = i + 1;
        int j = i + step;
        if (j >= n) {
            continue;
        }

        const ptrdiff_t data_step_bstride = (ptrdiff_t)step * data_bstride;
        const ptrdiff_t active_step_bstride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

        while (j < n) {
            int count = (n - j + step - 1) / step;
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);

            const int32_t *dptr = (const int32_t *)(data + (ptrdiff_t)j * (ptrdiff_t)stride);
            vint32m1_t vcur = __riscv_vlse32_v_i32m1(dptr, data_step_bstride, vl);
            vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vcur, pivot, vl);

            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vcur, pivot, vl);
            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vdiff, step, vl);
            vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

            vbool32_t m_kill = __riscv_vmor_mm_b32(m_le, m_rem0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1_m(m_kill, (int32_t *)(active + j), active_step_bstride, vzero, vl);

            j += (int)vl * step;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vkept_acc = vzero_u32;
    vint64m2_t vsum_acc = __riscv_vwadd_vv_i64m2(vzero32, vzero32, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vdata =
            __riscv_vlse32_v_i32m1((const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride), data_bstride, vl);
        vint32m1_t vact = __riscv_vle32_v_i32m1((const int32_t *)(active + i), vl);

        vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vact, 0, vl);

        vuint32m1_t vidu = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vidu, (uint32_t)i, vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
        vint32m1_t vth = __riscv_vadd_vx_i32m1(vidx, cutoff, vl);

        vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vdata, vth, vl);
        vbool32_t m_keep = __riscv_vmand_mm_b32(m_active, m_gt, vl);
        vbool32_t m_fail = __riscv_vmand_mm_b32(m_active, __riscv_vmnot_m_b32(m_gt, vl), vl);

        __riscv_vse32_v_i32m1_m(m_fail, (int32_t *)(active + i), __riscv_vmv_v_x_i32m1(0, vl), vl);

        vint32m1_t vdata_kept = __riscv_vmerge_vvm_i32m1(vzero32, vdata, m_keep, vl);
        vsum_acc = __riscv_vwadd_wv_i64m2(vsum_acc, vdata_kept, vl);

        vuint32m1_t vkept_add = __riscv_vmerge_vxm_u32m1(vzero_u32, 1u, m_keep, vl);
        vkept_acc = __riscv_vadd_vv_u32m1(vkept_acc, vkept_add, vl);

        i += (int)vl;
    }

    size_t vlred32 = __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t kept_red = __riscv_vredsum_vs_u32m1_u32m1(vkept_acc, vzero_u32, vlred32);
    uint32_t kept_buf[1];
    size_t one32 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_u32m1(kept_buf, kept_red, one32);
    int kept = (int)kept_buf[0];

    size_t vl64 = __riscv_vsetvl_e64m1(vlmax);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl64);
    vl64 = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t sum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vzero64, vl64);
    int64_t sum_buf[1];
    size_t one64 = __riscv_vsetvl_e64m1(1);
    __riscv_vse64_v_i64m1(sum_buf, sum_red, one64);
    long long sum = (long long)sum_buf[0];

    if (active_sum) {
        *active_sum = sum;
    }
    return kept;
}
