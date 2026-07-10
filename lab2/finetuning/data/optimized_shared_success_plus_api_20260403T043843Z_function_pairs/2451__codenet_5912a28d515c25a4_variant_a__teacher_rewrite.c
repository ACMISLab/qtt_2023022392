/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2451
 * Dataset record id: teacher::codenet_5912a28d515c25a4_variant_a::grounded_direct_v1
 * sample_id: codenet_5912a28d515c25a4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int repeated_stride_quality(const int *data, int n, int repeats, int stride, int limit, int *final_score) {
    if (data == 0 || final_score == 0 || n <= 0 || repeats <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    int prev_pass_sum = 0;

    for (int r = 0; r < repeats; ++r) {
        int pass_sum = 0;
        int qualified = 0;
        int start = r % stride;

        for (int i = start; i < n; i += stride) {
            int v = data[i];
            if (v >= limit) {
                pass_sum += v;
                qualified += 1;
            } else {
                pass_sum -= (limit - v);
            }
        }

        if (qualified == 0) {
            return 0;
        }

        if (r > 0 && pass_sum < prev_pass_sum / 2) {
            return 0;
        }

        score += pass_sum;
        prev_pass_sum = pass_sum;
    }

    *final_score = score;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int repeated_stride_quality(const int *data, int n, int repeats, int stride, int limit, int *final_score)
{
    if (data == 0 || final_score == 0 || n <= 0 || repeats <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    int prev_pass_sum = 0;

    for (int r = 0; r < repeats; ++r) {
        int pass_sum = 0;
        int qualified = 0;
        int start = r % stride;

        if (start < n) {
            const int *base = data + start;
            int count = 1 + (n - 1 - start) / stride;
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
            int idx = 0;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vqacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            if (limit == (-2147483647 - 1)) {
                qualified = count;
                while (idx < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
                    vint32m1_t vs = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)idx * (ptrdiff_t)stride, byte_stride, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
                    idx += (int)vl;
                }
            } else {
                while (idx < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
                    vint32m1_t vs = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)idx * (ptrdiff_t)stride, byte_stride, vl);

                    vbool32_t ge_mask = __riscv_vmsgt_vx_i32m1_b32(vs, limit - 1, vl);
                    vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vs, limit, vl);
                    vint32m1_t vcontrib = __riscv_vadd_vx_i32m1_m(ge_mask, vdiff, limit, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vone = __riscv_vadd_vx_i32m1_m(ge_mask, vzero, 1, vl);
                    vqacc = __riscv_vadd_vv_i32m1(vqacc, vone, vl);

                    idx += (int)vl;
                }
            }

            size_t vlred = __riscv_vsetvl_e32m1((size_t)-1);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlred);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlred);
            pass_sum = __riscv_vmv_x_s_i32m1_i32(vsum);
            if (limit != (-2147483647 - 1)) {
                vint32m1_t vqsum = __riscv_vredsum_vs_i32m1_i32m1(vqacc, vzero, vlred);
                qualified = __riscv_vmv_x_s_i32m1_i32(vqsum);
            }
        }

        if (qualified == 0) {
            return 0;
        }

        if (r > 0 && pass_sum < prev_pass_sum / 2) {
            return 0;
        }

        score += pass_sum;
        prev_pass_sum = pass_sum;
    }

    *final_score = score;
    return 1;
}
