/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1977
 * Dataset record id: teacher::codenet_47820a174d82dada_variant_a::grounded_direct_v1
 * sample_id: codenet_47820a174d82dada_variant_a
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
long build_windowed_checksum_from_text(const char *str, int *values, int capacity, int stride, int gate)
{
    int pos = 0;
    int count = 0;
    long checksum = 0;

    if (capacity <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (str[pos] == ' ' || str[pos] == '\t') {
        pos++;
    }

    while (str[pos] != '\0' && count < capacity) {
        int sign = 1;
        int value = 0;
        int has_digit = 0;

        while (str[pos] == ' ' || str[pos] == '\t' || str[pos] == ',') {
            pos++;
        }

        if (str[pos] == '+' || str[pos] == '-') {
            sign = (str[pos] == '-') ? -1 : 1;
            pos++;
        }

        while (str[pos] >= '0' && str[pos] <= '9') {
            value = value * 10 + (str[pos] - '0');
            has_digit = 1;
            pos++;
        }

        if (!has_digit) {
            if (str[pos] == '\0') {
                break;
            }
            pos++;
            continue;
        }

        values[count] = sign * value;
        count++;
    }

    pos = 0;
    while (pos < count) {
        int base = values[pos];
        checksum += (long)base * (pos + 1);

        if (pos + stride < count) {
            int ahead = values[pos + stride];
            if (ahead - base > gate) {
                values[pos] = ahead - base;
            } else if (base - ahead > gate) {
                values[pos] = base + ahead;
            }
        }

        pos += stride;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long build_windowed_checksum_from_text(const char *str, int *values, int capacity, int stride, int gate)
{
    int pos = 0;
    int count = 0;
    long checksum = 0;

    if (capacity <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (str[pos] == ' ' || str[pos] == '\t') {
        pos++;
    }

    while (str[pos] != '\0' && count < capacity) {
        int sign = 1;
        int value = 0;
        int has_digit = 0;

        while (str[pos] == ' ' || str[pos] == '\t' || str[pos] == ',') {
            pos++;
        }

        if (str[pos] == '+' || str[pos] == '-') {
            sign = (str[pos] == '-') ? -1 : 1;
            pos++;
        }

        while (str[pos] >= '0' && str[pos] <= '9') {
            value = value * 10 + (str[pos] - '0');
            has_digit = 1;
            pos++;
        }

        if (!has_digit) {
            if (str[pos] == '\0') {
                break;
            }
            pos++;
            continue;
        }

        values[count] = sign * value;
        count++;
    }

    if (count <= 0) {
        return 0;
    }

    {
        int step_count = (count + stride - 1) / stride;
        int valid_steps = step_count - 1;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        size_t vlmax = __riscv_vsetvl_e64m2((size_t)(valid_steps > 0 ? valid_steps : 1));
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int k = 0;
        while (k < valid_steps) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(valid_steps - k));
            const int32_t *pbase = (const int32_t *)(values + (ptrdiff_t)k * (ptrdiff_t)stride);
            const int32_t *pahead = (const int32_t *)(values + (ptrdiff_t)(k + 1) * (ptrdiff_t)stride);

            vint32m1_t vbase = __riscv_vlse32_v_i32m1(pbase, byte_stride, vl);
            vint32m1_t vahead = __riscv_vlse32_v_i32m1(pahead, byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vpos = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
            vpos = __riscv_vadd_vx_u32m1(vpos, (uint32_t)(k * stride + 1), vl);
            vint32m1_t vweight = __riscv_vreinterpret_v_u32m1_i32m1(vpos);

            vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vbase, vweight, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);

            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vahead, vbase, vl);
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdelta, gate, vl);
            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdelta, -gate, vl);

            vint32m1_t vnew = vbase;
            vnew = __riscv_vmerge_vvm_i32m1(vnew, vdelta, m_gt, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vbase, vahead, vl);
            vnew = __riscv_vmerge_vvm_i32m1(vnew, vsum, m_lt, vl);

            __riscv_vsse32_v_i32m1((int32_t *)(values + (ptrdiff_t)k * (ptrdiff_t)stride), byte_stride, vnew, vl);

            k += (int)vl;
        }

        vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vlmax);
        __riscv_vse64_v_i64m1(&checksum, red, __riscv_vsetvl_e64m1(1));

        int last_idx = (step_count - 1) * stride;
        checksum += (long)values[last_idx] * (long)(last_idx + 1);
    }

    return checksum;
}
