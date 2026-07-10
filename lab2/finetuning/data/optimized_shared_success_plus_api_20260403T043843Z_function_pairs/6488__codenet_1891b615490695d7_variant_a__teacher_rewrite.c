/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6488
 * Dataset record id: teacher::codenet_1891b615490695d7_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1891b615490695d7_variant_a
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
int reduce_stride_prime_delta(const int *arr, int n, int stride, int *state) {
    int total = 0;
    if (stride <= 0) {
        stride = 1;
    }

    for (int idx = 0; idx < n; idx += stride) {
        int x = *(arr + idx);
        int is_prime = 1;

        if (x <= 1) {
            is_prime = 0;
        } else if ((x & 1) == 0) {
            is_prime = (x == 2);
        } else {
            for (int d = 3; d <= x / d; d += 2) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        if (is_prime) {
            state[idx] = state[idx] + 1;
            total += x;
        } else {
            state[idx] = state[idx] - 1;
            total -= (x & 1);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_prime_delta(const int *arr, int n, int stride, int *state)
{
    if (stride <= 0) {
        stride = 1;
    }

    if (n <= 0) {
        return 0;
    }

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vmaskedoff_i32 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vpos1 = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);

    for (int i = 0; i < count; i += (int)vl) {
        size_t remaining = (size_t)(count - i);
        vbool32_t mask_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        const int32_t *base_arr = (const int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride);
        int32_t *base_state = (int32_t *)(state + (ptrdiff_t)i * (ptrdiff_t)stride);

        vint32m1_t vx = __riscv_vlse32_v_i32m1_m(mask_active, base_arr, byte_stride, vl);
        vint32m1_t vstate = __riscv_vlse32_v_i32m1_m(mask_active, base_state, byte_stride, vl);

        vx = __riscv_vmerge_vvm_i32m1(vmaskedoff_i32, vx, mask_active, vl);
        vstate = __riscv_vmerge_vvm_i32m1(vmaskedoff_i32, vstate, mask_active, vl);

        vint32m1_t vpar = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t mask_odd = __riscv_vmsne_vx_i32m1_b32(vpar, 0, vl);
        vbool32_t mask_pos2 = __riscv_vmsgt_vx_i32m1_b32(vx, 2, vl);

        vbool32_t mask_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t mask_prime_even = __riscv_vmand_mm_b32(mask_active, mask_eq2, vl);

        vbool32_t mask_odd_cand = __riscv_vmand_mm_b32(mask_active, mask_odd, vl);
        mask_odd_cand = __riscv_vmand_mm_b32(mask_odd_cand, mask_pos2, vl);

        vbool32_t mask_probprime = mask_odd_cand;
        for (int d = 3;; d += 2) {
            vint32m1_t vquot = __riscv_vdiv_vx_i32m1(vx, d, vl);
            vbool32_t mask_ge_d = __riscv_vmsgt_vx_i32m1_b32(vquot, d - 1, vl);
            vbool32_t mask_continue = __riscv_vmand_mm_b32(mask_probprime, mask_ge_d, vl);
            if (__riscv_vcpop_m_b32(mask_continue, vl) == 0) {
                break;
            }
            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            vbool32_t mask_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t mask_divides = __riscv_vmand_mm_b32(mask_continue, mask_div0, vl);
            mask_probprime = __riscv_vmandn_mm_b32(mask_probprime, mask_divides, vl);
        }

        vbool32_t mask_prime = __riscv_vmor_mm_b32(mask_prime_even, mask_probprime, vl);

        vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vneg1, vpos1, mask_prime, vl);
        vint32m1_t vnew = __riscv_vadd_vv_i32m1(vstate, vdelta, vl);
        __riscv_vsse32_v_i32m1_m(mask_active, base_state, byte_stride, vnew, vl);

        vint32m1_t vnegpar = __riscv_vneg_v_i32m1(vpar, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vnegpar, vx, mask_prime, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
    }

    vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vacc, vmaskedoff_i32, vl);
    return __riscv_vmv_x_s_i32m1_i32(vtotal);
}
