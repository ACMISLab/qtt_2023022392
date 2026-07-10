/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1539
 * Dataset record id: teacher::codenet_3711659fa936e63f_variant_a::grounded_direct_v1
 * sample_id: codenet_3711659fa936e63f_variant_a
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
int find_and_strided_reduce(const int *arr, int n, int stride, int x) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int low = 0;
    int high = (n - 1) / stride;
    while (low <= high) {
        int mid = low + ((high - low) >> 1);
        int value = arr[mid * stride];
        if (value < x) {
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }

    int idx = low * stride;
    int acc = 0;
    while (idx < n) {
        int v = arr[idx];
        if (v >= x) {
            acc += (v - x);
        } else {
            acc -= (x - v);
        }
        idx += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_and_strided_reduce(const int *arr, int n, int stride, int x)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int low = 0;
    int high = (n - 1) / stride;
    while (low <= high) {
        int mid = low + ((high - low) >> 1);
        int value = arr[mid * stride];
        if (value < x) {
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }

    int last = (n - 1) / stride;
    if (low > last) {
        return 0;
    }

    int count = last - low + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const int32_t *base = (const int32_t *)arr + (ptrdiff_t)low * (ptrdiff_t)stride;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vint32m1_t vd = __riscv_vsub_vx_i32m1(vs, (int32_t)x, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vd, vl);

        i += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
