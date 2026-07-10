/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2051
 * Dataset record id: teacher::codenet_49b6f7a37693bab5_variant_a::grounded_direct_v1
 * sample_id: codenet_49b6f7a37693bab5_variant_a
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
int reduce_unflagged_by_stride(const int *data, int n, int *flag) {
    if (n <= 1) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        flag[i] = 0;
    }

    for (int step = 2; step <= (n - 1) / step; ++step) {
        int pivot = data[step];
        if (pivot <= 0) {
            continue;
        }

        for (int j = step * 2; j < n; j += step) {
            if (data[j] <= pivot) {
                flag[j] = 1;
            }
        }
    }

    int sum = 0;
    for (int i = 1; i < n; ++i) {
        if (flag[i] == 0) {
            sum += data[i];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_unflagged_by_stride(const int *data, int n, int *flag)
{
    if (n <= 1) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(flag + i), zeros, vl);
        i += (int)vl;
    }

    for (int step = 2; step <= (n - 1) / step; ++step) {
        int pivot = data[step];
        if (pivot <= 0) {
            continue;
        }

        int j = step * 2;
        if (j >= n) {
            continue;
        }

        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
        int remain = ((n - 1) - j) / step + 1;
        int processed = 0;

        for (; processed < remain; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(remain - processed));
            int base = j + processed * step;

            vint32m1_t vdata = __riscv_vlse32_v_i32m1((const int32_t *)(data + base), byte_stride, vl);
            vint32m1_t vold = __riscv_vlse32_v_i32m1((const int32_t *)(flag + base), byte_stride, vl);

            vbool32_t gt_pivot = __riscv_vmsgt_vx_i32m1_b32(vdata, pivot, vl);
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vnew = __riscv_vmerge_vxm_i32m1(ones, 0, gt_pivot, vl);

            vbool32_t old_set = __riscv_vmsgt_vx_i32m1_b32(vold, 0, vl);
            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vnew, 1, old_set, vl);

            __riscv_vsse32_v_i32m1((int32_t *)(flag + base), byte_stride, vout, vl);
            processed += (int)vl;
        }
    }

    int sum = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(n - 1));
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < n; i += (int)vlmax) {
        size_t remaining = (size_t)(n - i);
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

        vint32m1_t vdata = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(data + i), vlmax);
        vint32m1_t vflag = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(flag + i), vlmax);

        vbool32_t m_keep = __riscv_vmseq_vx_i32m1_b32(vflag, 0, vlmax);
        m_keep = __riscv_vmand_mm_b32(m_keep, m_active, vlmax);
        vacc = __riscv_vadd_vv_i32m1_m(m_keep, vacc, vdata, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    sum = (int)__riscv_vmv_x_s_i32m1_i32(vres);

    return sum;
}
