/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5462
 * Dataset record id: teacher::codenet_d932cfac000affea_variant_a::grounded_direct_v1
 * sample_id: codenet_d932cfac000affea_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int strided_reduce_add_decimal(int *digits, int digits_len, const int *input, int n, int stride, int gate)
{
    if (!digits || !input || digits_len <= 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    long long reduced = 0;
    int i = 0;
    while (i < n) {
        int v = *(input + i);
        if (v > gate) {
            reduced += (long long)(v - gate);
        } else if ((v & 1) != 0) {
            reduced += 1;
        }
        i += stride;
    }

    unsigned long long carry = (unsigned long long)reduced;
    int pos = 0;
    while (carry != 0ULL && pos < digits_len) {
        unsigned long long t = (unsigned long long)*(digits + pos) + (carry % 10ULL);
        *(digits + pos) = (int)(t % 10ULL);
        carry = (carry / 10ULL) + (t / 10ULL);
        pos++;
    }

    while (pos < digits_len) {
        if (*(digits + pos) < 10) {
            break;
        }
        *(digits + pos) -= 10;
        if (pos + 1 < digits_len) {
            *(digits + pos + 1) += 1;
        } else {
            carry += 1ULL;
        }
        pos++;
    }

    return (int)carry;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_reduce_add_decimal(int *digits, int digits_len, const int *input, int n, int stride, int gate)
{
    if (!digits || !input || digits_len <= 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int count = (n - 1) / stride + 1;
    size_t nvec = (size_t)count;
    size_t vlmax = __riscv_vsetvl_e32m1(nvec);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    size_t processed = 0;

    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vlmax);

    while (processed + vlmax <= nvec) {
        const int *base = input + (ptrdiff_t)processed * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);

        vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(v, gate, vlmax);
        vint32m1_t diff = __riscv_vsub_vx_i32m1(v, gate, vlmax);
        vint32m1_t contrib_gt = __riscv_vmerge_vvm_i32m1(vzero32, diff, gt, vlmax);

        vint32m1_t odd_bits = __riscv_vand_vx_i32m1(v, 1, vlmax);
        vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(odd_bits, 0, vlmax);
        vint32m1_t contrib_odd = __riscv_vmerge_vvm_i32m1(vzero32, vone32, odd, vlmax);
        contrib_odd = __riscv_vmerge_vvm_i32m1(contrib_odd, vzero32, gt, vlmax);

        vint32m1_t contrib = __riscv_vadd_vv_i32m1(contrib_gt, contrib_odd, vlmax);
        vint64m2_t contrib64 = __riscv_vsext_vf2_i64m2(contrib, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, contrib64, vlmax);
        processed += vlmax;
    }

    long long tail_sum = 0;
    const int *base = input + (ptrdiff_t)processed * (ptrdiff_t)stride;
    while (processed < nvec) {
        int v = *base;
        if (v > gate) {
            tail_sum += (long long)(v - gate);
        } else if ((v & 1) != 0) {
            tail_sum += 1;
        }
        base += stride;
        processed += 1;
    }

    vint64m1_t v_zero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v_zero, vlmax);
    long long reduced = __riscv_vmv_x_s_i64m1_i64(v_sum) + tail_sum;

    unsigned long long carry = (unsigned long long)reduced;
    int pos = 0;
    while (carry != 0ULL && pos < digits_len) {
        unsigned long long t = (unsigned long long)digits[pos] + (carry % 10ULL);
        digits[pos] = (int)(t % 10ULL);
        carry = (carry / 10ULL) + (t / 10ULL);
        pos++;
    }

    while (pos < digits_len) {
        if (digits[pos] < 10) {
            break;
        }
        digits[pos] -= 10;
        if (pos + 1 < digits_len) {
            digits[pos + 1] += 1;
        } else {
            carry += 1ULL;
        }
        pos++;
    }

    return (int)carry;
}
