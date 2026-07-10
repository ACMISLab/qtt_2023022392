/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7031
 * Dataset record id: teacher::codenet_b1ac573f4791806b_variant_a::grounded_direct_v1
 * sample_id: codenet_b1ac573f4791806b_variant_a
 * split: val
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
int accumulate_clamped_stride(int *arr, int n, int start, int stride, int delta, int clamp) {
    int idx = start;
    int step = stride > 0 ? stride : 1;
    int total = 0;

    while (idx < n) {
        int v = arr[idx] + delta;
        if (v > clamp) {
            v = clamp;
        } else if (v < -clamp) {
            v = -clamp;
        }
        arr[idx] = v;
        total += v;
        idx += step + ((idx & 3) == 0);
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_clamped_stride(int *arr, int n, int start, int stride, int delta, int clamp)
{
    int idx = start;
    int step = stride > 0 ? stride : 1;
    int total = 0;
    long byte_stride = (long)step * (long)sizeof(int);

    while (idx < n) {
        if ((idx & 3) == 0) {
            int v = arr[idx] + delta;
            if (v > clamp) {
                v = clamp;
            } else if (v < -clamp) {
                v = -clamp;
            }
            arr[idx] = v;
            total += v;
            idx += step + 1;
            continue;
        }

        long long rem = (long long)n - (long long)idx;
        int count_by_n = (int)((rem + (long long)step - 1LL) / (long long)step);

        int k_hit = -1;
        for (int k = 1; k <= 4; ++k) {
            long long probe = (long long)idx + (long long)k * (long long)step;
            if ((probe & 3LL) == 0LL) {
                k_hit = k;
                break;
            }
        }

        int count = (k_hit < 0 || k_hit > count_by_n) ? count_by_n : k_hit;
        int done = 0;

        size_t vl_acc = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl_acc);

        while (done < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
            vint32m1_t v = __riscv_vlse32_v_i32m1(arr + idx + (long long)done * (long long)step, byte_stride, vl);
            vint32m1_t vupd = __riscv_vadd_vx_i32m1(v, delta, vl);

            vbool32_t mlo = __riscv_vmslt_vx_i32m1_b32(vupd, -clamp, vl);
            vbool32_t mhi = __riscv_vmsgt_vx_i32m1_b32(vupd, clamp, vl);
            vint32m1_t vlo = __riscv_vmv_v_x_i32m1(-clamp, vl);
            vint32m1_t vhi = __riscv_vmv_v_x_i32m1(clamp, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vupd, vlo, mlo, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, vhi, mhi, vl);

            __riscv_vsse32_v_i32m1(arr + idx + (long long)done * (long long)step, byte_stride, vout, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);

            done += (int)vl;
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, 1), vl_acc);
        int32_t seg_sum = 0;
        __riscv_vse32_v_i32m1(&seg_sum, vred, 1);
        total += (int)seg_sum;

        idx += count * step;
    }

    return total;
}
