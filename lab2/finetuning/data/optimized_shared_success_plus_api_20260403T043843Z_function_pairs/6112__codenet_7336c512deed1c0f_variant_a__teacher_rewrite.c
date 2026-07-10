/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6112
 * Dataset record id: teacher::codenet_7336c512deed1c0f_variant_a::whitelist_strict_v1
 * sample_id: codenet_7336c512deed1c0f_variant_a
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
int capped_backstep_reduce(const int *values, int length, int start, int step, int threshold) {
    if (values == 0 || length <= 0 || step <= 0) return 0;
    if (start < 0) start = 0;
    if (start >= length) start = length - 1;

    int limit = start / step;
    if (limit > 9) limit = 9;

    int sum = 0;
    for (int i = 0; i <= limit; ++i) {
        int idx = start - i * step;
        int x = *(values + idx);
        if (x >= threshold) {
            sum += x - threshold;
        } else {
            sum += x;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int capped_backstep_reduce(const int *values, int length, int start, int step, int threshold)
{
    if (values == 0 || length <= 0 || step <= 0) return 0;
    if (start < 0) start = 0;
    if (start >= length) start = length - 1;

    int limit = start / step;
    if (limit > 9) limit = 9;

    int count = limit + 1;
    if (count <= 0) return 0;

    ptrdiff_t byte_stride = -((ptrdiff_t)step * (ptrdiff_t)sizeof(int));
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int32_t *base = (const int32_t *)(values + start - i * step);
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t m = __riscv_vmsge_vx_i32m1_b32(vx, (int32_t)threshold, vl);
        vint32m1_t vsub = __riscv_vsub_vx_i32m1(vx, (int32_t)threshold, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vx, vsub, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vsum);
}
