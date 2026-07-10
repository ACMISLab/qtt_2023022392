/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3348
 * Dataset record id: teacher::codenet_7f96bc3dd67dbb04_variant_a::grounded_direct_v1
 * sample_id: codenet_7f96bc3dd67dbb04_variant_a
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
long long sieve_like_stride_reduce(const int *arr, int n, int stride, int threshold, int *table) {
    if (!arr || !table || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (threshold < 0) threshold = 0;

    for (int i = 0; i < n; ++i) {
        table[i] = (arr[i] >= threshold) ? 1 : 0;
    }

    for (int i = 2; i < n; ++i) {
        if (table[i] == 1) {
            int pivot = arr[i];
            for (int j = i + i; j < n; j += i) {
                if (arr[j] <= pivot || ((j - i) % stride) != 0) {
                    table[j] = 0;
                }
            }
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; i += stride) {
        if (table[i]) {
            sum += arr[i];
        } else if (i > 0 && table[i - 1]) {
            table[i] = 2;
            sum += arr[i - 1];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long sieve_like_stride_reduce(const int *arr, int n, int stride, int threshold, int *table)
{
    if (!arr || !table || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (threshold < 0) threshold = 0;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1(arr + i, vl);
        vbool32_t m = __riscv_vmsge_vx_i32m1_b32(va, threshold, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vtbl = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        __riscv_vse32_v_i32m1(table + i, vtbl, vl);
        i += (int)vl;
    }

    for (i = 2; i < n; ++i) {
        if (table[i] == 1) {
            int pivot = arr[i];
            for (int j = i + i; j < n; j += i) {
                if (arr[j] <= pivot || ((j - i) % stride) != 0) {
                    table[j] = 0;
                }
            }
        }
    }

    long long sum = 0;

    if (stride == 1) {
        for (i = 0; i < n; ++i) {
            if (table[i]) {
                sum += arr[i];
            } else if (i > 0 && table[i - 1]) {
                table[i] = 2;
                sum += arr[i - 1];
            }
        }
        return sum;
    }

    if (table[0]) {
        sum += arr[0];
    }

    ptrdiff_t bstride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vl_acc = 0;
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, 1);

    i = stride;
    while (i < n) {
        int remaining_steps = ((n - 1 - i) / stride) + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_steps);
        if (vl_acc == 0) {
            vl_acc = vl;
            vacc = __riscv_vmv_v_x_i64m2(0, vl_acc);
        }

        vint32m1_t vtbl = __riscv_vlse32_v_i32m1(table + i, bstride, vl);
        vint32m1_t varr = __riscv_vlse32_v_i32m1(arr + i, bstride, vl);
        vbool32_t m_tbl_nz = __riscv_vmsne_vx_i32m1_b32(vtbl, 0, vl);

        vint32m1_t vtbl_prev = __riscv_vlse32_v_i32m1(table + i - 1, bstride, vl);
        vint32m1_t varr_prev = __riscv_vlse32_v_i32m1(arr + i - 1, bstride, vl);
        vbool32_t m_prev_nz = __riscv_vmsne_vx_i32m1_b32(vtbl_prev, 0, vl);

        vbool32_t m_tbl_z = __riscv_vmseq_vx_i32m1_b32(vtbl, 0, vl);
        vbool32_t m_use_prev = __riscv_vmand_mm_b32(m_prev_nz, m_tbl_z, vl);

        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcontrib32 = __riscv_vmerge_vvm_i32m1(vzero32, varr_prev, m_use_prev, vl);
        vcontrib32 = __riscv_vmerge_vvm_i32m1(vcontrib32, varr, m_tbl_nz, vl);

        vint32m1_t vtwo = __riscv_vmv_v_x_i32m1(2, vl);
        __riscv_vsse32_v_i32m1_m(m_use_prev, table + i, bstride, vtwo, vl);

        vint64m2_t vcontrib64 = __riscv_vsext_vf2_i64m2(vcontrib32, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vl);

        i += (int)vl * stride;
    }

    if (vl_acc != 0) {
        (void)__riscv_vsetvl_e64m2(vl_acc);
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl_acc);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl_acc);
        int64_t lane0 = 0;
        __riscv_vse64_v_i64m1(&lane0, vred, 1);
        sum += (long long)lane0;
    }

    return sum;
}
