/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2420
 * Dataset record id: teacher::codenet_57ba1b9855c8f6e8_variant_a::grounded_direct_v1
 * sample_id: codenet_57ba1b9855c8f6e8_variant_a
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
int stride_conditional_gcd_reduce(const int *data, int count, int stride, int gate, int *final_gcd) {
    if (final_gcd) {
        *final_gcd = 0;
    }
    if (data == 0 || final_gcd == 0 || count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    int running_gcd = 0;
    int score = 0;

    while (i < count) {
        int x = data[i * stride];
        if (x < 0) {
            x = -x;
        }

        if (running_gcd == 0) {
            running_gcd = x;
        } else {
            int a = running_gcd;
            int b = x;
            while (b != 0) {
                int r = a % b;
                a = b;
                b = r;
            }
            running_gcd = a;
        }

        if (running_gcd != 0 && (x / running_gcd) > gate) {
            score += x - running_gcd;
        } else if ((i & 1) == 0) {
            score += x;
        } else {
            score -= x;
        }

        i++;
    }

    *final_gcd = running_gcd;
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_gcd_reduce(const int *data, int count, int stride, int gate, int *final_gcd)
{
    if (final_gcd) {
        *final_gcd = 0;
    }
    if (data == 0 || final_gcd == 0 || count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int running_gcd = 0;
    int score = 0;
    int i = 0;

    for (; i < count && running_gcd != 1; ++i) {
        int x = data[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (x < 0) {
            x = -x;
        }

        if (running_gcd == 0) {
            running_gcd = x;
        } else {
            int a = running_gcd;
            int b = x;
            while (b != 0) {
                int r = a % b;
                a = b;
                b = r;
            }
            running_gcd = a;
        }

        if (running_gcd != 0 && (x / running_gcd) > gate) {
            score += x - running_gcd;
        } else if ((i & 1) == 0) {
            score += x;
        } else {
            score -= x;
        }
    }

    if (running_gcd == 1 && i < count) {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(count - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (i + (int)vlmax <= count) {
            vint32m1_t vx;
            if (stride == 1) {
                vx = __riscv_vle32_v_i32m1(data + i, vlmax);
            } else {
                vx = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vlmax);
            }

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vlmax);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vlmax);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vx, vneg, mneg, vlmax);

            vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i & 1), vlmax);
            vuint32m1_t parity = __riscv_vand_vx_u32m1(idx, 1u, vlmax);
            vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(parity, 0u, vlmax);

            vint32m1_t vabs_neg = __riscv_vneg_v_i32m1(vabs, vlmax);
            vint32m1_t vpar = __riscv_vmerge_vvm_i32m1(vabs, vabs_neg, modd, vlmax);

            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vabs, gate, vlmax);
            vint32m1_t vgt = __riscv_vsub_vx_i32m1(vabs, 1, vlmax);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vpar, vgt, mgt, vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vlmax);

            i += (int)vlmax;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vreduce = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        score += __riscv_vmv_x_s_i32m1_i32(vreduce);

        for (; i < count; ++i) {
            int x = data[(ptrdiff_t)i * (ptrdiff_t)stride];
            if (x < 0) {
                x = -x;
            }
            if (x > gate) {
                score += x - 1;
            } else if ((i & 1) == 0) {
                score += x;
            } else {
                score -= x;
            }
        }
    }

    *final_gcd = running_gcd;
    return score;
}
