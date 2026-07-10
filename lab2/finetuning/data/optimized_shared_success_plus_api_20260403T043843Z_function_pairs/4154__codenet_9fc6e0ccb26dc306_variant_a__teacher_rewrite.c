/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4154
 * Dataset record id: teacher::codenet_9fc6e0ccb26dc306_variant_a::grounded_direct_v1
 * sample_id: codenet_9fc6e0ccb26dc306_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int transform_strided_series(int *arr, int n, int stride, int cap)
{
    if (arr == 0 || n <= 0 || stride <= 0 || cap < 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        if (arr[i] > cap) {
            arr[i] = cap;
        } else if (arr[i] < -cap) {
            arr[i] = -cap;
        }
    }

    for (int base = 0; base < stride && base < n; ++base) {
        for (int i = base + stride; i < n; i += stride) {
            int key = arr[i];
            int j = i - stride;
            while (j >= base && arr[j] > key) {
                arr[j + stride] = arr[j];
                j -= stride;
            }
            arr[j + stride] = key;
        }
    }

    int sum = 0;
    int count = 0;
    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        if ((v & 1) == 0) {
            arr[i] = v / 2;
        } else {
            arr[i] = v * 3 + 1;
        }
        sum += arr[i];
        ++count;
    }

    return count > 0 ? (sum / count) : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform_strided_series(int *arr, int n, int stride, int cap)
{
    if (arr == 0 || n <= 0 || stride <= 0 || cap < 0) {
        return 0;
    }

    int neg_cap = -cap;
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(arr + i, vl);
        v = __riscv_vmin_vx_i32m1(v, cap, vl);
        v = __riscv_vmax_vx_i32m1(v, neg_cap, vl);
        __riscv_vse32_v_i32m1(arr + i, v, vl);
        i += (int)vl;
    }

    for (int base = 0; base < stride && base < n; ++base) {
        for (int i = base + stride; i < n; i += stride) {
            int key = arr[i];
            int j = i - stride;
            while (j >= base && arr[j] > key) {
                arr[j + stride] = arr[j];
                j -= stride;
            }
            arr[j + stride] = key;
        }
    }

    int logical_count = (n + stride - 1) / stride;
    if (logical_count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)logical_count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int idx = 0; idx < logical_count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(logical_count - idx));
        ptrdiff_t base_off = (ptrdiff_t)idx * (ptrdiff_t)stride;

        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(arr + base_off), byte_stride, vl);

        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(__riscv_vand_vx_i32m1(v, 1, vl), 0, vl);
        vint32m1_t veven = __riscv_vsra_vx_i32m1(v, 1, vl);
        vint32m1_t vodd = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(v, 3, vl), 1, vl);

        vint32m1_t diff = __riscv_vsub_vv_i32m1(veven, vodd, vl);
        vint32m1_t out = __riscv_vadd_vv_i32m1_m(meven, vodd, diff, vl);

        __riscv_vsse32_v_i32m1((int32_t *)(arr + base_off), byte_stride, out, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, out, vl);
        idx += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);
    return sum / logical_count;
}
