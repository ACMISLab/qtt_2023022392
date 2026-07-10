/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1481
 * Dataset record id: teacher::codenet_354ad2eddfdb4eca_variant_a::grounded_direct_v1
 * sample_id: codenet_354ad2eddfdb4eca_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int parse_numbers_with_stride_and_reduce(const char *input, int length, int stride, int *out, int out_len) {
    int i = 0;
    int count = 0;
    int reduction = 0;

    if (!input || !out || length <= 0 || out_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (i < length && count < out_len) {
        int neg = 0;
        int found_start = 0;

        while (i < length) {
            char ch = *(input + i);
            if (ch == '-') {
                neg = 1;
                found_start = 1;
                i += stride;
                break;
            }
            if (ch >= '0' && ch <= '9') {
                found_start = 1;
                break;
            }
            i += stride;
        }

        if (!found_start || i >= length) {
            break;
        }

        int value = 0;
        int has_digit = 0;
        while (i < length) {
            char ch = *(input + i);
            if (ch < '0' || ch > '9') {
                break;
            }
            value = (value << 3) + (value << 1) + (ch - '0');
            has_digit = 1;
            i += stride;
        }

        if (!has_digit) {
            continue;
        }

        if (neg) {
            value = -value;
        }

        *(out + count) = value;

        if (value < 0) {
            reduction += -value;
        } else if ((count & 1) == 0) {
            reduction += value;
        } else {
            reduction -= value;
        }

        count++;
    }

    i = 0;
    while (i < count) {
        int v = out[i];
        if ((v & 1) == 0) {
            out[i] = v / 2;
        } else if (v > 0) {
            out[i] = v + 3;
        } else {
            out[i] = v - 3;
        }
        i++;
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_numbers_with_stride_and_reduce(const char *input, int length, int stride,
                                        int *out, int out_len)
{
    int i = 0;
    int count = 0;

    if (!input || !out || length <= 0 || out_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (i < length && count < out_len) {
        int neg = 0;
        int found_start = 0;

        while (i < length) {
            char ch = *(input + i);
            if (ch == '-') {
                neg = 1;
                found_start = 1;
                i += stride;
                break;
            }
            if (ch >= '0' && ch <= '9') {
                found_start = 1;
                break;
            }
            i += stride;
        }

        if (!found_start || i >= length) {
            break;
        }

        int value = 0;
        int has_digit = 0;
        while (i < length) {
            char ch = *(input + i);
            if (ch < '0' || ch > '9') {
                break;
            }
            value = (value << 3) + (value << 1) + (ch - '0');
            has_digit = 1;
            i += stride;
        }

        if (!has_digit) {
            continue;
        }

        if (neg) {
            value = -value;
        }

        *(out + count) = value;
        count++;
    }

    int reduction = 0;
    if (count > 0) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t idx = 0;
        while (idx < (size_t)count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)count - idx);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(out + idx), vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)idx, vl);
            vuint32m1_t vodd_bits = __riscv_vand_vx_u32m1(vindex, 1u, vl);
            vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vodd_bits, 0u, vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vl);

            vint32m1_t vpar = __riscv_vmerge_vvm_i32m1(v, vneg, modd, vl);
            vint32m1_t vterm = __riscv_vmerge_vvm_i32m1(vpar, vabs, mneg, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vterm, vl);
            idx += vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

        int32_t red32 = 0;
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&red32, vred, vl1);
        reduction = (int)red32;
    }

    size_t idx = 0;
    while (idx < (size_t)count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)count - idx);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(out + idx), vl);

        vint32m1_t v_and1 = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(v_and1, 0, vl);

        vint32m1_t vdiv2 = __riscv_vsra_vx_i32m1(v, 1, vl);
        vint32m1_t vplus3 = __riscv_vadd_vx_i32m1(v, 3, vl);
        vint32m1_t vminus3 = __riscv_vsub_vx_i32m1(v, 3, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t voddadj = __riscv_vmerge_vvm_i32m1(vminus3, vplus3, mpos, vl);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(voddadj, vdiv2, meven, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + idx), vout, vl);

        idx += vl;
    }

    return reduction;
}
