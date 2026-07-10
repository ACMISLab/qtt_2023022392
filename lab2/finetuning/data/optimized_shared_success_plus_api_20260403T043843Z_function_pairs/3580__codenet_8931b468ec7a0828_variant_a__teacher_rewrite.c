/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3580
 * Dataset record id: teacher::codenet_8931b468ec7a0828_variant_a::grounded_direct_v1
 * sample_id: codenet_8931b468ec7a0828_variant_a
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
int count_stride_quadruple_matches(const int *arr, int len, int stride, int target) {
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int count = 0;
    for (int base = 0; base + 3 * stride < len; ++base) {
        int sum = *(arr + base)
                + *(arr + base + stride)
                + *(arr + base + 2 * stride)
                + *(arr + base + 3 * stride);

        if (sum == target) {
            count += 1;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_quadruple_matches(const int *arr, int len, int stride, int target)
{
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int limit = len - 3 * stride;
    if (limit <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    int base = 0;
    int step = (int)vlmax;
    for (; base + step <= limit; base += step) {
        vint32m1_t v0 = __riscv_vle32_v_i32m1(arr + base, vlmax);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(arr + base + stride, vlmax);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(arr + base + 2 * stride, vlmax);
        vint32m1_t v3 = __riscv_vle32_v_i32m1(arr + base + 3 * stride, vlmax);

        vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vlmax);
        vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vlmax);
        vint32m1_t sums = __riscv_vadd_vv_i32m1(s01, s23, vlmax);

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(sums, target, vlmax);
        vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vlmax);
    }

    if (base < limit) {
        const int rem = limit - base;

        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);

        vint32m1_t v0 = __riscv_vle32_v_i32m1_m(m, arr + base, vlmax);
        vint32m1_t v1 = __riscv_vle32_v_i32m1_m(m, arr + base + stride, vlmax);
        vint32m1_t v2 = __riscv_vle32_v_i32m1_m(m, arr + base + 2 * stride, vlmax);
        vint32m1_t v3 = __riscv_vle32_v_i32m1_m(m, arr + base + 3 * stride, vlmax);

        vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vlmax);
        vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vlmax);
        vint32m1_t sums = __riscv_vadd_vv_i32m1(s01, s23, vlmax);

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(sums, target, vlmax);
        meq = __riscv_vmand_mm_b32(meq, m, vlmax);
        vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
