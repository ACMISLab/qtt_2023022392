/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4772
 * Dataset record id: teacher::codenet_b98ea92f5c2b75ba_variant_a::grounded_direct_v1
 * sample_id: codenet_b98ea92f5c2b75ba_variant_a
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
int normalize_local_order_and_stride_sum(int *array, int n, int passes, int stride, int max_gap) {
    if (array == 0 || n <= 0) {
        return 0;
    }

    if (passes < 1) {
        passes = 1;
    } else if (passes > n) {
        passes = n;
    }

    for (int pass = 0; pass < passes; ++pass) {
        for (int j = 0; j < n - 1; ++j) {
            int *left = array + j;
            int *right = left + 1;
            if (*left > *right) {
                int tmp = *left;
                *left = *right;
                *right = tmp;
            } else {
                int gap = *right - *left;
                if (gap > max_gap) {
                    *right = *left + max_gap;
                }
            }
        }
    }

    int step = (stride > 0) ? stride : 1;
    int sum = 0;
    for (int i = 0; i < n; i += step) {
        int v = array[i];
        if (v >= 0) {
            sum += v;
        } else {
            sum -= v;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_local_order_and_stride_sum(int *array, int n, int passes, int stride, int max_gap)
{
    if (array == 0 || n <= 0) {
        return 0;
    }

    if (passes < 1) {
        passes = 1;
    } else if (passes > n) {
        passes = n;
    }

    for (int pass = 0; pass < passes; ++pass) {
        for (int j = 0; j < n - 1; ++j) {
            int *left = array + j;
            int *right = left + 1;
            if (*left > *right) {
                int tmp = *left;
                *left = *right;
                *right = tmp;
            } else {
                int gap = *right - *left;
                if (gap > max_gap) {
                    *right = *left + max_gap;
                }
            }
        }
    }

    int step = (stride > 0) ? stride : 1;
    int count = (n + step - 1) / step;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    const int *p = array;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int processed = 0;
    while (processed + (int)vlmax <= count) {
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)p, byte_stride, vlmax);
        vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vlmax);
        vint32m1_t xorv = __riscv_vxor_vv_i32m1(v, sign, vlmax);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(xorv, sign, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vlmax);

        processed += (int)vlmax;
        p += (ptrdiff_t)vlmax * (ptrdiff_t)step;
    }

    int sum = 0;
    if (processed) {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)&sum, red, 1);
    }

    int tail = count - processed;
    while (tail-- > 0) {
        int v = *p;
        sum += (v >= 0) ? v : -v;
        p += step;
    }

    return sum;
}
