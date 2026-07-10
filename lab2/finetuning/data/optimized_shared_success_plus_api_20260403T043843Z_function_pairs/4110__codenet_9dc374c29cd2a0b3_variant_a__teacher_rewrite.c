/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4110
 * Dataset record id: teacher::codenet_9dc374c29cd2a0b3_variant_a::grounded_direct_v1
 * sample_id: codenet_9dc374c29cd2a0b3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int count_nonzero_stride(const int *arr, int length, int stride) {
    int counter = 0;
    int i = 0;
    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }
    while (i < length) {
        if (*(arr + i) != 0) {
            counter++;
        }
        i += stride;
    }
    return counter;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_nonzero_stride(const int *arr, int length, int stride)
{
    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int count = ((length - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    int i = 0;
    const int *p = arr;

    while (i < count) {
        int remaining = count - i;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t v = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vacc = __riscv_vadd_vx_i32m1_m(m, vacc, 1, vl);
        p += (ptrdiff_t)vl * (ptrdiff_t)stride;
        i += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t counter;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&counter, vsum, vl1);
    return (int)counter;
}
