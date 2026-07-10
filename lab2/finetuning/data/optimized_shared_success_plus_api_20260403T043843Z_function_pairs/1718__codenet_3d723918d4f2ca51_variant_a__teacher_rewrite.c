/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1718
 * Dataset record id: teacher::codenet_3d723918d4f2ca51_variant_a::grounded_direct_v1
 * sample_id: codenet_3d723918d4f2ca51_variant_a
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
int stride_conditioned_reduce(int *arr, int n, int a, int b, int stride) {
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    long long x = (long long)a;
    long long y = (long long)b;
    if (x < 0) x = -x;
    if (y < 0) y = -y;

    long long factor;
    if (x == 0 && y == 0) {
        factor = 1;
    } else if (x == 0) {
        factor = y;
    } else if (y == 0) {
        factor = x;
    } else {
        while (y != 0) {
            long long r = x % y;
            x = y;
            y = r;
        }
        factor = x;
    }
    if (factor <= 0) factor = 1;

    long long acc = 0;
    int i = 0;
    int lane = 0;
    while (i < n) {
        int *cell = arr + i;
        int v = *cell;

        if (((long long)v % factor) == 0) {
            v = (int)((long long)v / factor);
        } else if ((lane & 1) == 0) {
            v += (int)(factor % 17 + 1);
        } else {
            v -= (int)(factor % 13 + 1);
        }

        *cell = v;
        acc += (long long)v * (lane + 1);

        i += stride;
        lane++;
    }

    if (acc > 2147483647LL) return 2147483647;
    if (acc < (-2147483647LL - 1LL)) return -2147483647 - 1;
    return (int)acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditioned_reduce(int *arr, int n, int a, int b, int stride)
{
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    long long x = (long long)a;
    long long y = (long long)b;
    if (x < 0) x = -x;
    if (y < 0) y = -y;

    long long factor;
    if (x == 0 && y == 0) {
        factor = 1;
    } else if (x == 0) {
        factor = y;
    } else if (y == 0) {
        factor = x;
    } else {
        while (y != 0) {
            long long r = x % y;
            x = y;
            y = r;
        }
        factor = x;
    }
    if (factor <= 0) factor = 1;

    const int add_delta = (int)(factor % 17 + 1);
    const int sub_delta = (int)(factor % 13 + 1);
    const int count = (n - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    int idx = 0;
    if (factor == 2147483648LL) {
        const int32_t int_min = (int32_t)0x80000000u;
        while (idx < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
            vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(arr + (ptrdiff_t)idx * (ptrdiff_t)stride), byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t glane = __riscv_vadd_vx_u32m1(vid, (uint32_t)idx, vl);
            vuint32m1_t parity = __riscv_vand_vx_u32m1(glane, 1u, vl);
            vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(parity, 0u, vl);

            vint32m1_t v_add = __riscv_vadd_vx_i32m1(vs, add_delta, vl);
            vint32m1_t v_sub = __riscv_vsub_vx_i32m1(vs, sub_delta, vl);
            vint32m1_t v_nondiv = __riscv_vmerge_vvm_i32m1(v_sub, v_add, m_even, vl);

            vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vs, 0, vl);
            vbool32_t m_intmin = __riscv_vmseq_vx_i32m1_b32(vs, int_min, vl);
            vbool32_t m_div = __riscv_vmor_mm_b32(m_zero, m_intmin, vl);

            vint32m1_t v_div = __riscv_vmv_v_x_i32m1(0, vl);
            v_div = __riscv_vmerge_vxm_i32m1(v_div, -1, m_intmin, vl);

            vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_nondiv, v_div, m_div, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(arr + (ptrdiff_t)idx * (ptrdiff_t)stride), byte_stride, v_out, vl);

            vuint32m1_t w_u = __riscv_vadd_vx_u32m1(glane, 1u, vl);
            vint32m1_t w_i32 = __riscv_vreinterpret_v_u32m1_i32m1(w_u);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v_out, vl);
            vint64m2_t w64 = __riscv_vsext_vf2_i64m2(w_i32, vl);
            vint64m2_t prod = __riscv_vmul_vv_i64m2(v64, w64, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, prod, vl);

            idx += (int)vl;
        }
    } else {
        const int32_t f32 = (int32_t)factor;
        while (idx < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
            vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(arr + (ptrdiff_t)idx * (ptrdiff_t)stride), byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t glane = __riscv_vadd_vx_u32m1(vid, (uint32_t)idx, vl);
            vuint32m1_t parity = __riscv_vand_vx_u32m1(glane, 1u, vl);
            vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(parity, 0u, vl);

            vint32m1_t v_add = __riscv_vadd_vx_i32m1(vs, add_delta, vl);
            vint32m1_t v_sub = __riscv_vsub_vx_i32m1(vs, sub_delta, vl);
            vint32m1_t v_nondiv = __riscv_vmerge_vvm_i32m1(v_sub, v_add, m_even, vl);

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vs, f32, vl);
            vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vint32m1_t v_div = __riscv_vdiv_vx_i32m1(vs, f32, vl);

            vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_nondiv, v_div, m_div, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(arr + (ptrdiff_t)idx * (ptrdiff_t)stride), byte_stride, v_out, vl);

            vuint32m1_t w_u = __riscv_vadd_vx_u32m1(glane, 1u, vl);
            vint32m1_t w_i32 = __riscv_vreinterpret_v_u32m1_i32m1(w_u);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v_out, vl);
            vint64m2_t w64 = __riscv_vsext_vf2_i64m2(w_i32, vl);
            vint64m2_t prod = __riscv_vmul_vv_i64m2(v64, w64, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, prod, vl);

            idx += (int)vl;
        }
    }

    const vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vacc_red = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vlmax);
    long long acc = __riscv_vmv_x_s_i64m1_i64(vacc_red);

    if (acc > 2147483647LL) return 2147483647;
    if (acc < (-2147483647LL - 1LL)) return -2147483647 - 1;
    return (int)acc;
}
