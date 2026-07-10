/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0578
 * Dataset record id: teacher::codenet_0691ea957244fa56_variant_a::skeleton_first_v1
 * sample_id: codenet_0691ea957244fa56_variant_a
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
int reduce_strided_intersections(const int *a_arr, const int *b_arr, int *acc, int n, int step_a, int step_b, int clamp)
{
    if (!a_arr || !b_arr || !acc || n <= 0 || step_a <= 0 || step_b <= 0) {
        return 0;
    }

    if (clamp < 0) {
        clamp = 0;
    }

    int a = step_a;
    int b = step_b;
    int total = 0;

    while (1) {
        while (a > b && b < n) {
            int vb = b_arr[b];
            if (vb >= clamp) {
                acc[b] += vb - clamp;
            } else {
                acc[b] += vb;
            }
            total += acc[b];
            b += step_b;
        }

        if (a == b && a < n) {
            int mix = a_arr[a] - b_arr[a];
            if (mix > clamp) {
                mix = clamp;
            } else if (mix < -clamp) {
                mix = -clamp;
            }
            acc[a] += mix;
            total += acc[a];
            a += step_a;
            b += step_b;
            continue;
        }

        if (a >= n && b >= n) {
            break;
        }

        if (a < n) {
            int va = a_arr[a];
            if (va > 0) {
                acc[a] += va;
                total += va;
            }
        }

        a += step_a;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_intersections(const int *a_arr, const int *b_arr, int *acc, int n, int step_a, int step_b, int clamp)
{
    if (!a_arr || !b_arr || !acc || n <= 0 || step_a <= 0 || step_b <= 0) {
        return 0;
    }

    if (clamp < 0) {
        clamp = 0;
    }

    int a = step_a;
    int b = step_b;
    int total = 0;
    ptrdiff_t byte_stride_b = (ptrdiff_t)step_b * (ptrdiff_t)sizeof(int);

    while (1) {
        while (a > b && b < n) {
            int limit = (a < n) ? a : n;
            int span = limit - b;
            int count = span / step_b;
            if ((span % step_b) != 0) {
                count += 1;
            }

            int processed = 0;
            while (processed < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
                const int *b_ptr = b_arr + b + processed * step_b;
                int *acc_ptr = acc + b + processed * step_b;

                vint32m1_t vb_vec = __riscv_vlse32_v_i32m1(b_ptr, byte_stride_b, vl);
                vint32m1_t acc_vec = __riscv_vlse32_v_i32m1(acc_ptr, byte_stride_b, vl);

                vint32m1_t vb_adj = __riscv_vsub_vx_i32m1(vb_vec, clamp, vl);
                vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vb_vec, clamp, vl);
                vb_adj = __riscv_vadd_vx_i32m1_m(m_lt, vb_adj, clamp, vl);

                vint32m1_t acc_new = __riscv_vadd_vv_i32m1(acc_vec, vb_adj, vl);
                __riscv_vsse32_v_i32m1(acc_ptr, byte_stride_b, acc_new, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(acc_new, vzero, vl);
                total += __riscv_vmv_x_s_i32m1_i32(vred);
                processed += (int)vl;
            }

            b += count * step_b;
        }

        if (a == b && a < n) {
            int mix = a_arr[a] - b_arr[a];
            if (mix > clamp) {
                mix = clamp;
            } else if (mix < -clamp) {
                mix = -clamp;
            }
            acc[a] += mix;
            total += acc[a];
            a += step_a;
            b += step_b;
            continue;
        }

        if (a >= n && b >= n) {
            break;
        }

        if (a < n) {
            int va = a_arr[a];
            if (va > 0) {
                acc[a] += va;
                total += va;
            }
        }

        a += step_a;
    }

    return total;
}
