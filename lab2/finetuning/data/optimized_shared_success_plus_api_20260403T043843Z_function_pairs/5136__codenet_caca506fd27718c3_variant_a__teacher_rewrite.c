/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5136
 * Dataset record id: teacher::codenet_caca506fd27718c3_variant_a::grounded_direct_v1
 * sample_id: codenet_caca506fd27718c3_variant_a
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
int sieve_stride_conditional_reduce(int n, unsigned char *prime_flag, const int *values, int *updates, int stride, int threshold, long long *reduction) {
    if (n < 0 || prime_flag == 0 || values == 0 || updates == 0 || reduction == 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    if (n >= 0) {
        prime_flag[0] = 0;
    }
    if (n >= 1) {
        prime_flag[1] = 0;
    }
    for (int i = 2; i <= n; ++i) {
        prime_flag[i] = 1;
    }

    for (int p = 2; p * p <= n; ++p) {
        if (prime_flag[p]) {
            for (int j = p * p; j <= n; j += p) {
                prime_flag[j] = 0;
            }
        }
    }

    long long sum = 0;
    int out_count = 0;
    for (int i = 0; i <= n; i += stride) {
        int x = *(values + i);
        int y;

        if (prime_flag[i]) {
            y = x - threshold;
            if (y < 0) {
                y = 0;
            }
            sum += (long long)y;
        } else {
            y = threshold - x;
            if (y < 0) {
                y = 0;
            }
            if ((i & 1) == 0) {
                sum -= (long long)(y >> 1);
            } else {
                sum += (long long)(y & 1);
            }
        }

        if (y > 0 && (out_count % 3 == 0)) {
            y += (i & 1);
        }

        updates[out_count] = y;
        out_count++;
    }

    *reduction = sum;
    return out_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_conditional_reduce(int n, unsigned char *prime_flag, const int *values, int *updates,
                                   int stride, int threshold, long long *reduction)
{
    if (n < 0 || prime_flag == 0 || values == 0 || updates == 0 || reduction == 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    prime_flag[0] = 0;
    if (n >= 1) {
        prime_flag[1] = 0;
    }
    for (int i = 2; i <= n; ++i) {
        prime_flag[i] = 1;
    }

    for (int p = 2; p * p <= n; ++p) {
        if (prime_flag[p]) {
            for (int j = p * p; j <= n; j += p) {
                prime_flag[j] = 0;
            }
        }
    }

    const int count = n / stride + 1;
    size_t remaining = (size_t)count;
    size_t vl = __riscv_vsetvl_e32m1(remaining);
    size_t vlmax = vl;
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    const ptrdiff_t value_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const ptrdiff_t flag_byte_stride = (ptrdiff_t)stride;

    size_t out_base = 0;
    int i0 = 0;
    while (out_base < (size_t)count) {
        remaining = (size_t)count - out_base;
        vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(values + i0), value_byte_stride, vl);
        vuint8mf4_t vpf = __riscv_vlse8_v_u8mf4((const uint8_t *)(prime_flag + i0), flag_byte_stride, vl);
        vbool32_t mask_prime = __riscv_vmsne_vx_u8mf4_b32(vpf, 0, vl);

        vint32m1_t y_prime = __riscv_vsub_vx_i32m1(vx, threshold, vl);
        y_prime = __riscv_vmax_vx_i32m1(y_prime, 0, vl);
        vint32m1_t y_nonprime = __riscv_vrsub_vx_i32m1(vx, threshold, vl);
        y_nonprime = __riscv_vmax_vx_i32m1(y_nonprime, 0, vl);
        vint32m1_t y_base = __riscv_vmerge_vvm_i32m1(y_nonprime, y_prime, mask_prime, vl);

        vint32m1_t idx_parity;
        if ((stride & 1) == 0) {
            idx_parity = __riscv_vmv_v_x_i32m1(i0 & 1, vl);
        } else {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1, vl);
            if (i0 & 1) {
                vpar = __riscv_vxor_vx_u32m1(vpar, 1, vl);
            }
            idx_parity = __riscv_vreinterpret_v_u32m1_i32m1(vpar);
        }
        vbool32_t mask_odd = __riscv_vmsne_vx_i32m1_b32(idx_parity, 0, vl);

        vint32m1_t y_half = __riscv_vsra_vx_i32m1(y_nonprime, 1, vl);
        vint32m1_t delta_even = __riscv_vneg_v_i32m1(y_half, vl);
        vint32m1_t delta_odd = __riscv_vand_vx_i32m1(y_nonprime, 1, vl);
        vint32m1_t delta_nonprime = __riscv_vmerge_vvm_i32m1(delta_even, delta_odd, mask_odd, vl);
        vint32m1_t delta32 = __riscv_vmerge_vvm_i32m1(delta_nonprime, y_prime, mask_prime, vl);

        vint64m2_t delta64 = __riscv_vwadd_vx_i64m2(delta32, 0, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, delta64, vl);

        vbool32_t mask_ypos = __riscv_vmsgt_vx_i32m1_b32(y_base, 0, vl);
        vuint32m1_t vout = __riscv_vid_v_u32m1(vl);
        vout = __riscv_vadd_vx_u32m1(vout, (uint32_t)out_base, vl);
        vuint32m1_t vrem3 = __riscv_vremu_vx_u32m1(vout, 3, vl);
        vbool32_t mask_mod3 = __riscv_vmseq_vx_u32m1_b32(vrem3, 0, vl);

        vint32m1_t y_plus = __riscv_vadd_vv_i32m1(y_base, idx_parity, vl);
        vint32m1_t y_mod3 = __riscv_vmerge_vvm_i32m1(y_base, y_plus, mask_mod3, vl);
        vint32m1_t y_out = __riscv_vmerge_vvm_i32m1(y_base, y_mod3, mask_ypos, vl);

        __riscv_vse32_v_i32m1((int32_t *)(updates + out_base), y_out, vl);

        out_base += vl;
        i0 += (int)vl * stride;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    long long sum = 0;
    __riscv_vse64_v_i64m1((int64_t *)&sum, vred, 1);

    *reduction = sum;
    return count;
}
