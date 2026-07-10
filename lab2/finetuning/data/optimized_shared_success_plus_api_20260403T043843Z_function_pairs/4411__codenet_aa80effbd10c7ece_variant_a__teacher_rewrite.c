/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4411
 * Dataset record id: teacher::codenet_aa80effbd10c7ece_variant_a::grounded_direct_v1
 * sample_id: codenet_aa80effbd10c7ece_variant_a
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
int parse_digits_update_reduce(const char *src, int src_len, int *dst, int dst_len, int step, int bias) {
    int i = 0;
    int count = 0;

    if (step < 1) {
        step = 1;
    }

    while (i < src_len && count < dst_len) {
        while (i < src_len && (src[i] < '0' || src[i] > '9')) {
            i++;
        }
        if (i >= src_len) {
            break;
        }

        int value = 0;
        while (i < src_len && src[i] >= '0' && src[i] <= '9') {
            value = value * 10 + (src[i] - '0');
            i++;
        }
        dst[count] = value;
        count++;
    }

    int j = 0;
    while (j < count) {
        if ((dst[j] & 1) == 0) {
            dst[j] += bias;
        } else {
            dst[j] -= bias;
        }
        j++;
    }

    int reduced = 0;
    int k = 0;
    while (k < count) {
        reduced += dst[k];
        k += step;
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_digits_update_reduce(const char *src, int src_len, int *dst, int dst_len, int step, int bias)
{
    int i = 0;
    int count = 0;

    if (step < 1) {
        step = 1;
    }

    while (i < src_len && count < dst_len) {
        while (i < src_len && (src[i] < '0' || src[i] > '9')) {
            i++;
        }
        if (i >= src_len) {
            break;
        }

        int value = 0;
        while (i < src_len && src[i] >= '0' && src[i] <= '9') {
            value = value * 10 + (src[i] - '0');
            i++;
        }
        dst[count] = value;
        count++;
    }

    int j = 0;
    while (j < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(dst + j), vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(__riscv_vand_vx_i32m1(v, 1, vl), 0, vl);
        vint32m1_t vplus = __riscv_vadd_vx_i32m1(v, bias, vl);
        vint32m1_t vminus = __riscv_vsub_vx_i32m1(v, bias, vl);
        vint32m1_t out = __riscv_vmerge_vvm_i32m1(vminus, vplus, m_even, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + j), out, vl);
        j += (int)vl;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    if (step == 1) {
        int k = 0;
        while (k < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(dst + k), vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
            k += (int)vl;
        }
    } else {
        int k = 0;
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
        while (k < count) {
            int remaining = ((count - 1 - k) / step) + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(dst + k), byte_stride, vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vs, vl);
            k += (int)vl * step;
        }
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
