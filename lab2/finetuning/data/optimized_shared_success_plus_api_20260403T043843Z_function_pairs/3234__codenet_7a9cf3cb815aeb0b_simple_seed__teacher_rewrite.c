/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3234
 * Dataset record id: teacher::codenet_7a9cf3cb815aeb0b_simple_seed::grounded_direct_v1
 * sample_id: codenet_7a9cf3cb815aeb0b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void bubble_sort(int N, float *restrict A) {
    int nchange = 0;

    for (int i = 0; i < N; ++i) {
        for (int j = N - 1; j > i; --j) {
            float x0 = A[j - 1];
            float x1 = A[j];
            if (x0 > x1) {
                A[j - 1] = x1;
                A[j] = x0;
                nchange++;
            }
        }
    }

    volatile float sink = (float)nchange;
    for (int i = 0; i < N; ++i) {
        sink = A[i];
    }
    (void)sink;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bubble_sort(int N, float *restrict A)
{
    long byte_stride = (long)(2 * sizeof(float));
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vchange = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int pass = 0; pass < N; ++pass) {
        int start = pass & 1;
        int npairs = (N - start) / 2;
        int p = 0;

        while (p < npairs) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(npairs - p));
            float *left_ptr = A + start + (p * 2);
            float *right_ptr = left_ptr + 1;

            vfloat32m1_t vleft = __riscv_vlse32_v_f32m1(left_ptr, byte_stride, vl);
            vfloat32m1_t vright = __riscv_vlse32_v_f32m1(right_ptr, byte_stride, vl);
            vbool32_t swap_mask = __riscv_vmfgt_vv_f32m1_b32(vleft, vright, vl);

            vfloat32m1_t out_left = __riscv_vmerge_vvm_f32m1(vleft, vright, swap_mask, vl);
            vfloat32m1_t out_right = __riscv_vmerge_vvm_f32m1(vright, vleft, swap_mask, vl);
            __riscv_vsse32_v_f32m1(left_ptr, byte_stride, out_left, vl);
            __riscv_vsse32_v_f32m1(right_ptr, byte_stride, out_right, vl);

            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
            vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vl);
            vuint32m1_t vinc = __riscv_vmerge_vvm_u32m1(vzero, vone, swap_mask, vl);
            vchange = __riscv_vadd_vv_u32m1(vchange, vinc, vl);

            p += (int)vl;
        }
    }

    vuint32m1_t vz = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vchange, vz, vlmax);
    unsigned int nchange_u = 0;
    __riscv_vse32_v_u32m1(&nchange_u, vred, 1);
    int nchange = (int)nchange_u;

    volatile float sink = (float)nchange;
    for (int i = 0; i < N; ++i) {
        sink = A[i];
    }
    (void)sink;
}
