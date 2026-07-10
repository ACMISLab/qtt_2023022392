/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3962
 * Dataset record id: teacher::codenet_978929cbf5f6a81e_variant_a::grounded_direct_v1
 * sample_id: codenet_978929cbf5f6a81e_variant_a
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
int build_prime_strided_prefix(int n, int stride, unsigned char *prime, const int *values, int *prefix_out)
{
    if (n <= 1 || stride <= 0 || prime == 0 || values == 0 || prefix_out == 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        prime[i] = 1;
        prefix_out[i] = 0;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i <= n / i; ++i) {
        if (!prime[i]) {
            continue;
        }
        for (int j = i * i; j < n; j += i) {
            prime[j] = 0;
        }
    }

    int running = 0;
    int selected = 0;
    for (int t = 0; t < n; ++t) {
        int idx = (int)(((long long)t * stride) % n);
        int v = *(values + idx);

        if (prime[idx]) {
            running += v;
            ++selected;
        } else if ((idx & 1) == 0) {
            running -= (v >= 0) ? v : -v;
        } else {
            running += (v & 3);
        }

        prefix_out[idx] = running;
    }

    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_strided_prefix(int n, int stride, unsigned char *prime, const int *values, int *prefix_out)
{
    if (n <= 1 || stride <= 0 || prime == 0 || values == 0 || prefix_out == 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        prime[i] = 1;
        prefix_out[i] = 0;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i <= n / i; ++i) {
        if (!prime[i]) {
            continue;
        }
        for (int j = i * i; j < n; j += i) {
            prime[j] = 0;
        }
    }

    int running = 0;
    int selected = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t prime_stride = (ptrdiff_t)stride;

    for (int t = 0; t < n; ) {
        int idx0 = (int)(((long long)t * (long long)stride) % (long long)n);
        int remain = n - t;
        int no_wrap = 1 + (n - 1 - idx0) / stride;
        int count = (remain < no_wrap) ? remain : no_wrap;

        for (int done = 0; done < count; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(count - done));
            int base_idx = idx0 + done * stride;

            vint32m4_t v_vals = __riscv_vlse32_v_i32m4(values + base_idx, byte_stride, vl);
            vuint8m1_t v_prime_u8 = __riscv_vlse8_v_u8m1(prime + base_idx, prime_stride, vl);
            vbool8_t mask_prime = __riscv_vmsne_vx_u8m1_b8(v_prime_u8, 0, vl);

            vint32m4_t v_zero = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t v_sign = __riscv_vsra_vx_i32m4(v_vals, 31, vl);
            vint32m4_t v_xor = __riscv_vxor_vv_i32m4(v_vals, v_sign, vl);
            vint32m4_t delta_even = __riscv_vsub_vv_i32m4(v_sign, v_xor, vl);
            vint32m4_t delta_odd = __riscv_vand_vx_i32m4(v_vals, 3, vl);

            vint32m4_t delta_nonprime;
            if ((stride & 1) == 0) {
                delta_nonprime = ((base_idx & 1) == 0) ? delta_even : delta_odd;
            } else {
                vuint32m4_t v_lane = __riscv_vid_v_u32m4(vl);
                vuint32m4_t v_lane_parity = __riscv_vand_vx_u32m4(v_lane, 1, vl);
                vbool8_t mask_even = __riscv_vmseq_vx_u32m4_b8(v_lane_parity, (unsigned int)(base_idx & 1), vl);

                delta_nonprime = delta_odd;
                vint32m4_t delta_diff = __riscv_vsub_vv_i32m4(delta_even, delta_odd, vl);
                delta_nonprime = __riscv_vadd_vv_i32m4_m(mask_even, delta_nonprime, delta_diff, vl);
            }

            vint32m4_t delta = delta_nonprime;
            vint32m4_t prime_diff = __riscv_vsub_vv_i32m4(v_vals, delta, vl);
            delta = __riscv_vadd_vv_i32m4_m(mask_prime, delta, prime_diff, vl);

            vint32m4_t prefix = delta;
            for (size_t offset = 1; offset < vl; offset <<= 1) {
                vint32m4_t shifted = __riscv_vslideup_vx_i32m4(v_zero, prefix, offset, vl);
                prefix = __riscv_vadd_vv_i32m4(prefix, shifted, vl);
            }

            vint32m4_t v_running = __riscv_vmv_v_x_i32m4(running, vl);
            vint32m4_t v_out = __riscv_vadd_vv_i32m4(v_running, prefix, vl);
            __riscv_vsse32_v_i32m4(prefix_out + base_idx, byte_stride, v_out, vl);

            selected += (int)__riscv_vcpop_m_b8(mask_prime, vl);

            vint32m4_t v_last = __riscv_vslidedown_vx_i32m4(v_out, (size_t)(vl - 1), vl);
            int32_t last_val;
            __riscv_vse32_v_i32m4(&last_val, v_last, 1);
            running = (int)last_val;

            done += (int)vl;
        }

        t += count;
    }

    return selected;
}
