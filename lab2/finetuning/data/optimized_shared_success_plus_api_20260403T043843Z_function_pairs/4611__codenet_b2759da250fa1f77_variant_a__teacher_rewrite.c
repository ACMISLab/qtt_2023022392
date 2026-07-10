/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4611
 * Dataset record id: teacher::codenet_b2759da250fa1f77_variant_a::grounded_direct_v1
 * sample_id: codenet_b2759da250fa1f77_variant_a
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
int accumulate_factor_signatures(int n, int stride, unsigned char *alive, int *signature) {
    int i, j;
    int total = 0;

    if (n < 0 || stride <= 0 || alive == 0 || signature == 0) {
        return 0;
    }

    for (i = 0; i <= n; ++i) {
        alive[i] = 1;
        signature[i * stride] = 0;
    }

    if (n >= 0) {
        alive[0] = 0;
    }
    if (n >= 1) {
        alive[1] = 0;
    }

    for (i = 2; i <= n; ++i) {
        if (alive[i]) {
            int self_idx = i * stride;
            signature[self_idx] += i;

            for (j = i + i; j <= n; j += i) {
                int idx = j * stride;
                alive[j] = 0;
                signature[idx] += i;

                if (((j / i) & 1) != 0) {
                    signature[idx] -= 1;
                } else {
                    signature[idx] += 1;
                }
            }
        }
    }

    for (i = 2; i <= n; ++i) {
        int v = signature[i * stride];
        if (alive[i]) {
            total += v;
        } else if ((v & 1) == 0) {
            total -= v / 2;
        } else {
            total += v - i;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_factor_signatures(int n, int stride, unsigned char *alive, int *signature)
{
    int i;
    int total = 0;

    if (n < 0 || stride <= 0 || alive == 0 || signature == 0) {
        return 0;
    }

    {
        int count = n + 1;
        int base = 0;
        while (base < count) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(count - base));
            vuint8m1_t ones = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(alive + base), ones, vl);
            base += (int)vl;
        }
    }

    {
        int count = n + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int base = 0;
        while (base < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - base));
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(signature + (ptrdiff_t)base * (ptrdiff_t)stride, byte_stride, zeros, vl);
            base += (int)vl;
        }
    }

    if (n >= 0) {
        alive[0] = 0;
    }
    if (n >= 1) {
        alive[1] = 0;
    }

    for (i = 2; i <= n; ++i) {
        if (alive[i]) {
            int self_idx = i * stride;
            signature[self_idx] += i;

            {
                int maxk = n / i;
                int k = 2;
                ptrdiff_t sig_byte_stride = (ptrdiff_t)i * (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
                ptrdiff_t alive_byte_stride = (ptrdiff_t)i;

                while (k <= maxk) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(maxk - k + 1));
                    int j0 = k * i;
                    int idx0 = j0 * stride;

                    int32_t *sig_ptr = (int32_t *)(signature + (ptrdiff_t)idx0);
                    uint8_t *alive_ptr = (uint8_t *)(alive + (ptrdiff_t)j0);

                    vint32m1_t vs = __riscv_vlse32_v_i32m1(sig_ptr, sig_byte_stride, vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t parity = __riscv_vand_vx_u32m1(vid, 1u, vl);
                    vuint32m1_t parity2 = __riscv_vsll_vx_u32m1(parity, 1, vl);
                    vint32m1_t parity2_i = __riscv_vreinterpret_v_u32m1_i32m1(parity2);

                    vint32m1_t sign;
                    if ((k & 1) == 0) {
                        sign = __riscv_vrsub_vx_i32m1(parity2_i, 1, vl);
                    } else {
                        sign = __riscv_vsub_vx_i32m1(parity2_i, 1, vl);
                    }

                    vint32m1_t vnew = __riscv_vadd_vx_i32m1(vs, i, vl);
                    vnew = __riscv_vadd_vv_i32m1(vnew, sign, vl);

                    __riscv_vsse32_v_i32m1(sig_ptr, sig_byte_stride, vnew, vl);

                    vuint8m1_t zeros8 = __riscv_vmv_v_x_u8m1(0, vl);
                    __riscv_vsse8_v_u8m1(alive_ptr, alive_byte_stride, zeros8, vl);

                    k += (int)vl;
                }
            }
        }
    }

    for (i = 2; i <= n; ++i) {
        int v = signature[i * stride];
        if (alive[i]) {
            total += v;
        } else if ((v & 1) == 0) {
            total -= v / 2;
        } else {
            total += v - i;
        }
    }

    return total;
}
