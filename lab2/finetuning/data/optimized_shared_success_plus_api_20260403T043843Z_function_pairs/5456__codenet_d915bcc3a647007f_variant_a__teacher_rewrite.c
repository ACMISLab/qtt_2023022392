/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5456
 * Dataset record id: teacher::codenet_d915bcc3a647007f_variant_a::grounded_direct_v1
 * sample_id: codenet_d915bcc3a647007f_variant_a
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
int reduce_strided_signal(const int *data, int length, int step) {
    if (data == 0 || length <= 0 || step <= 0) {
        return 0;
    }

    int idx = step;
    int total = 0;

    while (idx < length && idx < 600) {
        int prev = *(data + idx - step);
        int curr = *(data + idx);
        int mixed = (prev * prev + curr * step);

        if ((curr - prev) > step) {
            total += mixed;
        } else {
            total += mixed / 2;
        }

        idx += step;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_signal(const int *data, int length, int step)
{
    if (data == 0 || length <= 0 || step <= 0) {
        return 0;
    }

    int limit = (length < 600) ? length : 600;
    if (step >= limit) {
        return 0;
    }

    int count = (limit - 1) / step;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    size_t n = (size_t)count;
    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    size_t processed = 0;

    while (processed + vlmax <= n) {
        const int *prev_ptr = data + (ptrdiff_t)processed * (ptrdiff_t)step;
        const int *curr_ptr = prev_ptr + step;

        vint32m1_t vprev = __riscv_vlse32_v_i32m1(prev_ptr, byte_stride, vlmax);
        vint32m1_t vcurr = __riscv_vlse32_v_i32m1(curr_ptr, byte_stride, vlmax);

        vint32m1_t diff = __riscv_vsub_vv_i32m1(vcurr, vprev, vlmax);
        vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(diff, step, vlmax);

        vint32m1_t prev_sq = __riscv_vmul_vv_i32m1(vprev, vprev, vlmax);
        vint32m1_t curr_mul = __riscv_vmul_vx_i32m1(vcurr, step, vlmax);
        vint32m1_t mixed = __riscv_vadd_vv_i32m1(prev_sq, curr_mul, vlmax);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(mixed, 31, vlmax);
        vint32m1_t odd = __riscv_vand_vx_i32m1(mixed, 1, vlmax);
        vint32m1_t bias = __riscv_vand_vv_i32m1(sign, odd, vlmax);
        vint32m1_t mixed_adj = __riscv_vadd_vv_i32m1(mixed, bias, vlmax);
        vint32m1_t half = __riscv_vsra_vx_i32m1(mixed_adj, 1, vlmax);

        vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(half, mixed, gt, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, contrib, vlmax);

        processed += vlmax;
    }

    int tail_sum = 0;
    const int *prev_ptr = data + (ptrdiff_t)processed * (ptrdiff_t)step;
    const int *curr_ptr = prev_ptr + step;
    while (processed < n) {
        int prev = *prev_ptr;
        int curr = *curr_ptr;
        int mixed = prev * prev + curr * step;
        if ((curr - prev) > step) {
            tail_sum += mixed;
        } else {
            tail_sum += mixed / 2;
        }
        prev_ptr += step;
        curr_ptr += step;
        processed += 1;
    }

    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc, v_zero, vlmax);
    int vec_sum = __riscv_vmv_x_s_i32m1_i32(v_sum);
    return vec_sum + tail_sum;
}
