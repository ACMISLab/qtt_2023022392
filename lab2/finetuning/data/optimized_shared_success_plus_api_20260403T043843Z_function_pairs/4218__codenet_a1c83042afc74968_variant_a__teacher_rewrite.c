/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4218
 * Dataset record id: teacher::codenet_a1c83042afc74968_variant_a::grounded_direct_v1
 * sample_id: codenet_a1c83042afc74968_variant_a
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
int stride_flag_adjust_reduce(int *arr, int *flag, int n, int base_step, int threshold) {
    if (n <= 0) {
        return 0;
    }
    if (base_step < 1) {
        base_step = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (flag[i] == 0) {
            continue;
        }

        int pivot = arr[i];
        int jump = (i % base_step) + 1;

        for (int j = i + jump; j < n; j += jump) {
            int delta = arr[j] - pivot;
            if (delta > threshold) {
                arr[j] -= threshold;
                flag[j] = 0;
            } else if (delta < -threshold) {
                arr[j] += threshold;
                flag[j] = 0;
            } else {
                arr[j] += delta / 2;
            }
        }
    }

    int sum = 0;
    for (int k = 0; k < n; k += base_step) {
        if (flag[k] != 0) {
            sum += arr[k];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_flag_adjust_reduce(int *arr, int *flag, int n, int base_step, int threshold)
{
    if (n <= 0) {
        return 0;
    }
    if (base_step < 1) {
        base_step = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (flag[i] == 0) {
            continue;
        }

        int pivot = arr[i];
        int jump = (i % base_step) + 1;
        int start = i + jump;
        if (start >= n) {
            continue;
        }

        int count = ((n - 1 - start) / jump) + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)jump * (ptrdiff_t)sizeof(int);
        int neg_threshold = -threshold;

        for (int t = 0; t < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
            int base_index = start + t * jump;

            vint32m1_t vsrc = __riscv_vlse32_v_i32m1(arr + base_index, byte_stride, vl);
            vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vsrc, pivot, vl);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdelta, threshold, vl);
            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdelta, neg_threshold, vl);

            vint32m1_t vshift = __riscv_vsra_vx_i32m1(vdelta, 1, vl);
            vint32m1_t vodd = __riscv_vand_vx_i32m1(vdelta, 1, vl);
            vint32m1_t vneg = __riscv_vsra_vx_i32m1(vdelta, 31, vl);
            vint32m1_t vneg1 = __riscv_vand_vx_i32m1(vneg, 1, vl);
            vint32m1_t vinc = __riscv_vand_vv_i32m1(vodd, vneg1, vl);
            vint32m1_t vhalf = __riscv_vadd_vv_i32m1(vshift, vinc, vl);

            vint32m1_t velse = __riscv_vadd_vv_i32m1(vsrc, vhalf, vl);
            vint32m1_t vgtv = __riscv_vsub_vx_i32m1(vsrc, threshold, vl);
            vint32m1_t vltv = __riscv_vadd_vx_i32m1(vsrc, threshold, vl);

            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(velse, vgtv, m_gt, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, vltv, m_lt, vl);
            __riscv_vsse32_v_i32m1(arr + base_index, byte_stride, vout, vl);

            vint32m1_t vflag = __riscv_vlse32_v_i32m1(flag + base_index, byte_stride, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vflag = __riscv_vmerge_vvm_i32m1(vflag, vzero, m_gt, vl);
            vflag = __riscv_vmerge_vvm_i32m1(vflag, vzero, m_lt, vl);
            __riscv_vsse32_v_i32m1(flag + base_index, byte_stride, vflag, vl);

            t += (int)vl;
        }
    }

    int count = ((n - 1) / base_step) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)base_step * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int t = 0; t < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
        int base_index = t * base_step;

        vint32m1_t vflag = __riscv_vlse32_v_i32m1(flag + base_index, byte_stride, vl);
        vint32m1_t varr = __riscv_vlse32_v_i32m1(arr + base_index, byte_stride, vl);
        vbool32_t m_keep = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), varr, m_keep, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vl);

        t += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
