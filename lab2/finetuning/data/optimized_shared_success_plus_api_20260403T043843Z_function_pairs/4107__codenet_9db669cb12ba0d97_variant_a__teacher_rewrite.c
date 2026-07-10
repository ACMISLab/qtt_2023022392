/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4107
 * Dataset record id: teacher::codenet_9db669cb12ba0d97_variant_a::grounded_direct_v1
 * sample_id: codenet_9db669cb12ba0d97_variant_a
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
int count_strided_k_sum(const int *data, int length, int picks, int target, int stride, int *buffer_a, int *buffer_b) {
    if (picks == 0) {
        return target == 0 ? 1 : 0;
    }
    if (!data || !buffer_a || !buffer_b || length <= 0 || picks < 0 || target < 0 || stride <= 0) {
        return 0;
    }

    int width = target + 1;
    int cells = (picks + 1) * width;

    for (int i = 0; i < cells; ++i) {
        buffer_a[i] = 0;
        buffer_b[i] = 0;
    }
    buffer_a[0] = 1;

    for (int idx = 0; idx < length; idx += stride) {
        int v = data[idx];
        if (v < 0 || v > target) {
            continue;
        }

        for (int i = 0; i < cells; ++i) {
            buffer_b[i] = buffer_a[i];
        }

        for (int k = 1; k <= picks; ++k) {
            int *dst_row = buffer_b + k * width;
            const int *src_row = buffer_a + (k - 1) * width;
            for (int s = v; s <= target; ++s) {
                int ways = src_row[s - v];
                if (ways != 0) {
                    dst_row[s] += ways;
                }
            }
        }

        int *tmp = buffer_a;
        buffer_a = buffer_b;
        buffer_b = tmp;
    }

    return buffer_a[picks * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sum(const int *data, int length, int picks, int target, int stride, int *buffer_a, int *buffer_b)
{
    if (picks == 0) {
        return target == 0 ? 1 : 0;
    }
    if (!data || !buffer_a || !buffer_b || length <= 0 || picks < 0 || target < 0 || stride <= 0) {
        return 0;
    }

    int width = target + 1;
    int cells = (picks + 1) * width;

    {
        int remaining = cells;
        int *pa = buffer_a;
        int *pb = buffer_b;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(pa, vz, vl);
            __riscv_vse32_v_i32m1(pb, vz, vl);
            pa += (int)vl;
            pb += (int)vl;
            remaining -= (int)vl;
        }
    }
    buffer_a[0] = 1;

    for (int idx = 0; idx < length; idx += stride) {
        int v = data[idx];
        if (v < 0 || v > target) {
            continue;
        }

        {
            int remaining = cells;
            const int *pa = buffer_a;
            int *pb = buffer_b;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t va = __riscv_vle32_v_i32m1(pa, vl);
                __riscv_vse32_v_i32m1(pb, va, vl);
                pa += (int)vl;
                pb += (int)vl;
                remaining -= (int)vl;
            }
        }

        for (int k = 1; k <= picks; ++k) {
            int *dst_row = buffer_b + k * width;
            const int *src_row = buffer_a + (k - 1) * width;

            {
                int remaining = width - v;
                const int *psrc = src_row;
                int *pdst = dst_row + v;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(psrc, vl);
                    vint32m1_t vdst = __riscv_vle32_v_i32m1(pdst, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                    __riscv_vse32_v_i32m1(pdst, vsum, vl);
                    psrc += (int)vl;
                    pdst += (int)vl;
                    remaining -= (int)vl;
                }
            }
        }

        int *tmp = buffer_a;
        buffer_a = buffer_b;
        buffer_b = tmp;
    }

    return buffer_a[picks * width + target];
}
