/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1853
 * Dataset record id: teacher::codenet_425fd7bcef3c641c_variant_a::grounded_direct_v1
 * sample_id: codenet_425fd7bcef3c641c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int approx(const int *arr, int n, int d) {
    int acc = 0;
    if (arr == 0 || n <= 0 || d <= 0) {
        return 0;
    }
    for (int x = 0; x < n; x += d) {
        int v = *(arr + x);
        if (v > 0) {
            acc += v * v;
        } else {
            acc -= v;
        }
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int approx(const int *arr, int n, int d)
{
    if (arr == 0 || n <= 0 || d <= 0) {
        return 0;
    }

    int count = (n + d - 1) / d;
    ptrdiff_t stride_bytes = (ptrdiff_t)d * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    while (idx < count) {
        uint32_t rem = (uint32_t)(count - idx);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

        const int32_t *base = (const int32_t *)(arr + (size_t)idx * (size_t)d);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, base, stride_bytes, vlmax);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vsq = __riscv_vmul_vv_i32m1(v, v, vlmax);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, v, vlmax);

        vint32m1_t delta = __riscv_vsub_vv_i32m1(vsq, vneg, vlmax);
        vint32m1_t term = __riscv_vadd_vv_i32m1_m(mpos, vneg, delta, vlmax);

        vacc = __riscv_vadd_vv_i32m1_m(m, vacc, term, vlmax);
        idx += (int)vlmax;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
