/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5140
 * Dataset record id: teacher::codenet_cad9e7b9cfaee0ef_variant_a::grounded_direct_v1
 * sample_id: codenet_cad9e7b9cfaee0ef_variant_a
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
int prime_guided_stride_update(int *arr, int n, int stride, int upper_bound, int *is_prime) {
    if (arr == 0 || is_prime == 0 || n <= 0 || stride <= 0 || upper_bound < 2) {
        return 0;
    }

    for (int i = 0; i <= upper_bound; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int p = 2; p * p <= upper_bound; ++p) {
        if (is_prime[p]) {
            for (int m = p * p; m <= upper_bound; m += p) {
                is_prime[m] = 0;
            }
        }
    }

    int reduced = 0;
    for (int i = 0; i < n; ++i) {
        int pos = i * stride;
        int v = arr[pos];
        int a = v < 0 ? -v : v;

        if (a <= upper_bound && is_prime[a]) {
            arr[pos] = v + (i & 3);
        } else {
            arr[pos] = v - 1;
        }
        reduced += arr[pos];
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_guided_stride_update(int *arr, int n, int stride, int upper_bound, int *is_prime)
{
    if (arr == 0 || is_prime == 0 || n <= 0 || stride <= 0 || upper_bound < 2) {
        return 0;
    }

    for (int i = 0; i <= upper_bound; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int p = 2; p * p <= upper_bound; ++p) {
        if (is_prime[p]) {
            for (int m = p * p; m <= upper_bound; m += p) {
                is_prime[m] = 0;
            }
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    uint32_t ub = (uint32_t)upper_bound;

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    size_t vlmax = vl;
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; i += (int)vl) {
        vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vraw = __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vuint32m1_t vux = __riscv_vreinterpret_v_i32m1_u32m1(vraw);
        vuint32m1_t vsgn = __riscv_vsrl_vx_u32m1(vux, 31, vl);
        vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vmsk = __riscv_vsub_vv_u32m1(vzero_u32, vsgn, vl);
        vuint32m1_t vabsu = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vux, vmsk, vl), vmsk, vl);

        vbool32_t m_inrange = __riscv_vmsleu_vx_u32m1_b32(vabsu, ub, vl);
        vuint32m1_t vidx_bytes = __riscv_vsll_vx_u32m1(vabsu, 2, vl);
        vint32m1_t vprime = __riscv_vloxei32_v_i32m1_m(m_inrange, is_prime, vidx_bytes, vl);
        vbool32_t m_prime = __riscv_vmsne_vx_i32m1_b32(vprime, 0, vl);
        vbool32_t m_take = __riscv_vmand_mm_b32(m_inrange, m_prime, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vadd = __riscv_vand_vx_u32m1(vi, 3u, vl);
        vint32m1_t vadd_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vadd);

        vint32m1_t v_plus = __riscv_vadd_vv_i32m1(vraw, vadd_i32, vl);
        vint32m1_t v_minus = __riscv_vsub_vx_i32m1(vraw, 1, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(v_minus, v_plus, m_take, vl);

        __riscv_vsse32_v_i32m1(arr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vout, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
