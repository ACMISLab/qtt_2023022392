/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4400
 * Dataset record id: teacher::codenet_a9c8ecab99b83b21_variant_a::grounded_direct_v1
 * sample_id: codenet_a9c8ecab99b83b21_variant_a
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
int stride_bucket_reduce(const int *values, int *marks, int n, int stride, int unchecked, int checked, int *sum_out)
{
    if (!values || !marks || !sum_out || n <= 0 || stride <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    int head = 0;
    while (head < n && *(marks + head) != unchecked) {
        head++;
    }
    if (head >= n) {
        *sum_out = 0;
        return 0;
    }

    int total = 0;
    int groups = 0;

    do {
        int pivot = *(values + head);
        int cursor = head;
        int local = 0;

        while (cursor < n) {
            int *mark_ptr = marks + cursor;
            int v = *(values + cursor);

            if (*mark_ptr == unchecked) {
                local += v;
                if (v <= pivot || (((cursor - head) / stride) % 3 == 1)) {
                    *mark_ptr = checked;
                }
            } else if ((((cursor - head) / stride) % 2) == 0) {
                local -= v;
            }

            cursor += stride;
        }

        if (local >= 0) {
            total += local;
        } else {
            total += (-local) / 2;
        }

        groups++;
        head++;
        while (head < n && *(marks + head) != unchecked) {
            head++;
        }
    } while (head < n);

    *sum_out = total;
    return groups;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_bucket_reduce(const int *values, int *marks, int n, int stride, int unchecked, int checked, int *sum_out)
{
    if (!values || !marks || !sum_out || n <= 0 || stride <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    int head = 0;
    while (head < n && marks[head] != unchecked) {
        head++;
    }
    if (head >= n) {
        *sum_out = 0;
        return 0;
    }

    int total = 0;
    int groups = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    do {
        const int pivot = values[head];
        const int count = 1 + (n - 1 - head) / stride;

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vchecked = __riscv_vmv_v_x_i32m1(checked, vlmax);

        for (int i = 0; i < count; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            const int32_t *vbase = (const int32_t *)(values + (ptrdiff_t)head + (ptrdiff_t)i * (ptrdiff_t)stride);
            int32_t *mbase = (int32_t *)(marks + (ptrdiff_t)head + (ptrdiff_t)i * (ptrdiff_t)stride);

            const vint32m1_t vvals = __riscv_vlse32_v_i32m1(vbase, byte_stride, vl);
            const vint32m1_t vmarks = __riscv_vlse32_v_i32m1(mbase, byte_stride, vl);

            const vbool32_t m_unchecked = __riscv_vmseq_vx_i32m1_b32(vmarks, unchecked, vl);

            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            const vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

            const vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(vk, 1u, vl), 0u, vl);
            const vbool32_t m_mod3_1 =
                __riscv_vmseq_vx_u32m1_b32(__riscv_vremu_vx_u32m1(vk, 3u, vl), 1u, vl);

            const vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vvals, m_unchecked, vl);
            const vbool32_t m_not_unchecked = __riscv_vmnot_m_b32(m_unchecked, vl);
            const vbool32_t m_sub = __riscv_vmand_mm_b32(m_not_unchecked, m_even, vl);
            const vint32m1_t vsub = __riscv_vmerge_vvm_i32m1(vzero, vvals, m_sub, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);
            vacc = __riscv_vsub_vv_i32m1(vacc, vsub, vl);

            const vbool32_t m_le_pivot = __riscv_vmsle_vx_i32m1_b32(vvals, pivot, vl);
            const vbool32_t m_upd = __riscv_vmand_mm_b32(m_unchecked, __riscv_vmor_mm_b32(m_le_pivot, m_mod3_1, vl), vl);
            __riscv_vsse32_v_i32m1_m(m_upd, mbase, byte_stride, vchecked, vl);

            i += (int)vl;
        }

        const int local = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax));
        total += (local >= 0) ? local : ((-local) / 2);

        groups++;
        head++;
        while (head < n && marks[head] != unchecked) {
            head++;
        }
    } while (head < n);

    *sum_out = total;
    return groups;
}
