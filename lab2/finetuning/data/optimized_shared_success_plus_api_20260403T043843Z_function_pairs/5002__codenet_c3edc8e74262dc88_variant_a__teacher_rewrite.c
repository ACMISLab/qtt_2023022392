/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5002
 * Dataset record id: teacher::codenet_c3edc8e74262dc88_variant_a::grounded_direct_v1
 * sample_id: codenet_c3edc8e74262dc88_variant_a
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
int scan_backward_strided_best(const int *a, int n, int index, int count, int stride, int penalty, int *out)
{
    if (a == 0 || out == 0 || n <= 0 || index <= 0 || count <= 0) {
        return 0;
    }
    if (index > n) {
        index = n;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int global_sum = 0;
    for (int end = 0; end < index; ++end) {
        int used = 0;
        int running = 0;
        int best = 0;
        int has_best = 0;

        for (int i = end; i >= 0; --i) {
            int offset = end - i;
            if (offset % stride != 0) {
                continue;
            }

            running += *(a + i);
            used++;

            int candidate = running - used * penalty;
            if (!has_best || candidate > best) {
                best = candidate;
                has_best = 1;
            }

            if (used == count) {
                break;
            }
        }

        *(out + end) = has_best ? best : 0;
        global_sum += *(out + end);
    }

    return global_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_backward_strided_best(const int *a, int n, int index, int count, int stride, int penalty, int *out)
{
    if (a == 0 || out == 0 || n <= 0 || index <= 0 || count <= 0) {
        return 0;
    }
    if (index > n) {
        index = n;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int global_sum = 0;
    long neg_byte_stride = -((long)stride * (long)sizeof(int));
    const int int_min = (-2147483647 - 1);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vbest_init = __riscv_vmv_v_x_i32m1(int_min, vlmax);

    for (int end = 0; end < index; ++end) {
        int max_used = end / stride + 1;
        if (max_used > count) {
            max_used = count;
        }

        int cand_offset = 0;
        vint32m1_t vbest = vbest_init;

        for (int t = 0; t < max_used;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max_used - t));
            const int *base = a + end - t * stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, neg_byte_stride, vl);
            vint32m1_t w = __riscv_vsub_vx_i32m1(v, penalty, vl);

            vint32m1_t p = w;
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
            for (size_t offset = 1; offset < vl; offset <<= 1) {
                vint32m1_t shifted = __riscv_vslideup_vx_i32m1(zero, p, offset, vl);
                p = __riscv_vadd_vv_i32m1(p, shifted, vl);
            }

            vint32m1_t cand = __riscv_vadd_vx_i32m1(p, cand_offset, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, cand, vl);

            vint32m1_t last = __riscv_vslidedown_vx_i32m1(p, vl - 1, vl);
            cand_offset += __riscv_vmv_x_s_i32m1_i32(last);

            t += (int)vl;
        }

        vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vbest, vbest_init, vlmax);
        int best = __riscv_vmv_x_s_i32m1_i32(red);

        out[end] = best;
        global_sum += best;
    }

    return global_sum;
}
