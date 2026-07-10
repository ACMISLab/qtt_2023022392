/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4580
 * Dataset record id: teacher::codenet_b1449c75cc8c1a03_variant_a::grounded_direct_v1
 * sample_id: codenet_b1449c75cc8c1a03_variant_a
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
int filter_sort_reduce_stride(int *arr, int n, int stride, int pivot, long long *reduced_sum) {
    if (n <= 0 || arr == 0 || reduced_sum == 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int write = 0;
    long long sum = 0;

    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        if (v >= pivot) {
            arr[write] = v;
            write++;
            sum += (long long)v * (i + 1);
        } else {
            sum -= (long long)(pivot - v);
        }
    }

    for (int i = 0; i < write; ++i) {
        for (int j = i + 1; j < write; ++j) {
            if (arr[i] < arr[j]) {
                int tmp = arr[i];
                arr[i] = arr[j];
                arr[j] = tmp;
            }
        }
    }

    *reduced_sum = sum;
    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_sort_reduce_stride(int *arr, int n, int stride, int pivot, long long *reduced_sum)
{
    if (n <= 0 || arr == 0 || reduced_sum == 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int write = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int total = (n - 1) / stride + 1;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int t = 0; t < total; t += (int)vlmax) {
        size_t remaining = (size_t)(total - t);
        size_t chunk = remaining < vlmax ? remaining : vlmax;

        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)chunk, vlmax);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m_active, arr + (ptrdiff_t)t * stride, byte_stride, vlmax);

        vbool32_t m_hi = __riscv_vmsge_vx_i32m1_b32(v, pivot, vlmax);
        m_hi = __riscv_vmand_mm_b32(m_hi, m_active, vlmax);

        size_t pop = __riscv_vcpop_m_b32(m_hi, vlmax);
        if (pop != 0) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m_hi, vlmax);
            __riscv_vse32_v_i32m1(arr + write, packed, pop);
            write += (int)pop;
        }

        const vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vidx, (uint32_t)t, vlmax);
        const vuint32m1_t v_i = __riscv_vmul_vx_u32m1(vstep, (uint32_t)stride, vlmax);
        const vuint32m1_t v_ip1 = __riscv_vadd_vx_u32m1(v_i, 1u, vlmax);

        const vint64m2_t vprod = __riscv_vwmulsu_vv_i64m2(v, v_ip1, vlmax);

        const vint32m1_t vdiff32 = __riscv_vsub_vx_i32m1(v, pivot, vlmax);
        const vint64m2_t vdiff64 = __riscv_vsext_vf2_i64m2(vdiff32, vlmax);

        vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vdiff64, vprod, m_hi, vlmax);
        vcontrib = __riscv_vmerge_vvm_i64m2(vzero64, vcontrib, m_active, vlmax);
        vsum = __riscv_vadd_vv_i64m2(vsum, vcontrib, vlmax);
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero1, vlmax);
    int64_t red_tmp[1];
    size_t vl1 = __riscv_vsetvl_e64m1(1);
    __riscv_vse64_v_i64m1(red_tmp, red, vl1);
    long long sum = (long long)red_tmp[0];

    for (int i = 0; i < write; ++i) {
        for (int j = i + 1; j < write; ++j) {
            if (arr[i] < arr[j]) {
                int tmp = arr[i];
                arr[i] = arr[j];
                arr[j] = tmp;
            }
        }
    }

    *reduced_sum = sum;
    return write;
}
