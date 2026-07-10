/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3132
 * Dataset record id: teacher::codenet_7639e0fae225ad7f_variant_a::grounded_direct_v1
 * sample_id: codenet_7639e0fae225ad7f_variant_a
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
int fuse_strided_residual_reduce(const int *x, const int *y, int n, int stride, int target, int *trace) {
    if (x == 0 || y == 0 || trace == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int hit_count = 0;
    int running_sum = 0;

    for (int i = 0; i < n; i += stride) {
        int xi = *(x + i);
        int yi = *(y + i);
        int residual = target - xi - yi;

        if (residual >= 0) {
            running_sum += residual;
            if ((residual % 3) == 0) {
                hit_count++;
            }
        } else {
            running_sum -= -residual;
        }

        trace[i] = running_sum;

        for (int j = i + 1; j < n && j < i + stride; ++j) {
            trace[j] = running_sum;
        }
    }

    return hit_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_strided_residual_reduce(const int *x, const int *y, int n, int stride, int target, int *trace)
{
    if (x == 0 || y == 0 || trace == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int hit_count = 0;
    int running_sum = 0;

    if (stride == 1) {
        for (int i = 0; i < n; ++i) {
            int residual = target - x[i] - y[i];
            running_sum += residual;
            if (residual >= 0 && (residual % 3) == 0) {
                hit_count++;
            }
            trace[i] = running_sum;
        }
        return hit_count;
    }

    for (int i = 0; i < n; i += stride) {
        int residual = target - x[i] - y[i];
        running_sum += residual;
        if (residual >= 0 && (residual % 3) == 0) {
            hit_count++;
        }

        int limit = i + stride;
        if (limit > n) {
            limit = n;
        }

        int *dst = trace + i;
        int remaining = limit - i;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vmv_v_x_i32m1(running_sum, vl);
            __riscv_vse32_v_i32m1((int32_t *)dst, v, vl);
            dst += (ptrdiff_t)vl;
            remaining -= (int)vl;
        }
    }

    return hit_count;
}
