/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1068
 * Dataset record id: teacher::codenet_25a9c0819377f3a1_variant_a::grounded_direct_v1
 * sample_id: codenet_25a9c0819377f3a1_variant_a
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
int decimal_string_to_windowed_score(const char *s, int frac_digits, int stride, int *digits, int max_digits, long long *score) {
    int sign = 1;
    int start = 0;
    int dot = -1;
    int len = 0;
    int count = 0;
    int frac_count = 0;
    int i = 0;
    long long acc = 0;

    if (!s || !digits || !score || max_digits <= 0 || frac_digits < 0) {
        return -1;
    }

    if (s[0] == '-') {
        sign = -1;
        start = 1;
    } else if (s[0] == '+') {
        start = 1;
    }

    i = start;
    while (*(s + i) != '\0') {
        if (*(s + i) == '.' && dot < 0) {
            dot = i;
        }
        i++;
    }
    len = i;
    if (dot < 0) {
        dot = len;
    }

    i = start;
    while (i < dot && count < max_digits) {
        char c = *(s + i);
        if (c >= '0' && c <= '9') {
            digits[count] = c - '0';
            count++;
        }
        i++;
    }

    i = dot;
    if (i < len && *(s + i) == '.') {
        i++;
    }

    while (frac_count < frac_digits && count < max_digits) {
        if (i < len) {
            char c = *(s + i);
            if (c >= '0' && c <= '9') {
                digits[count] = c - '0';
                count++;
                frac_count++;
            }
            i++;
        } else {
            digits[count] = 0;
            count++;
            frac_count++;
        }
    }

    i = 1;
    while (i < count) {
        if (digits[i] < digits[i - 1]) {
            int lifted = digits[i] + (digits[i - 1] - digits[i] + 1) / 2;
            digits[i] = lifted > 9 ? 9 : lifted;
        }
        i++;
    }

    if (stride <= 0) {
        stride = 1;
    }

    i = 0;
    while (i < count) {
        int v = digits[i];
        if (v >= 5) {
            acc += (long long)sign * (v + i);
        } else {
            acc -= (long long)(v * (i + 1));
        }
        i += stride;
    }

    *score = acc;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decimal_string_to_windowed_score(const char *s, int frac_digits, int stride, int *digits, int max_digits, long long *score)
{
    int sign = 1;
    int start = 0;
    int dot = -1;
    int len = 0;
    int count = 0;
    int frac_count = 0;
    int i = 0;
    long long acc = 0;

    if (!s || !digits || !score || max_digits <= 0 || frac_digits < 0) {
        return -1;
    }

    if (s[0] == '-') {
        sign = -1;
        start = 1;
    } else if (s[0] == '+') {
        start = 1;
    }

    i = start;
    while (*(s + i) != '\0') {
        if (*(s + i) == '.' && dot < 0) {
            dot = i;
        }
        i++;
    }
    len = i;
    if (dot < 0) {
        dot = len;
    }

    i = start;
    while (i < dot && count < max_digits) {
        char c = *(s + i);
        if (c >= '0' && c <= '9') {
            digits[count] = c - '0';
            count++;
        }
        i++;
    }

    i = dot;
    if (i < len && *(s + i) == '.') {
        i++;
    }

    while (frac_count < frac_digits && count < max_digits) {
        if (i < len) {
            char c = *(s + i);
            if (c >= '0' && c <= '9') {
                digits[count] = c - '0';
                count++;
                frac_count++;
            }
            i++;
        } else {
            digits[count] = 0;
            count++;
            frac_count++;
        }
    }

    i = 1;
    while (i < count) {
        if (digits[i] < digits[i - 1]) {
            int lifted = digits[i] + (digits[i - 1] - digits[i] + 1) / 2;
            digits[i] = lifted > 9 ? 9 : lifted;
        }
        i++;
    }

    if (stride <= 0) {
        stride = 1;
    }

    i = 0;
    if (count > 0) {
        size_t steps_total = (size_t)((count + stride - 1) / stride);
        size_t vlmax = __riscv_vsetvl_e64m2(steps_total);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        size_t steps_done = 0;
        while (steps_done < steps_total) {
            size_t remaining = steps_total - steps_done;
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            vint32m1_t vdig32 = __riscv_vlse32_v_i32m1(digits + i, byte_stride, vl);
            vuint32m1_t vseq = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx_u32 = __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vseq, (uint32_t)stride, vl), (uint32_t)i, vl);
            vint32m1_t vidx32 = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u32);

            vint64m2_t vdig64 = __riscv_vsext_vf2_i64m2(vdig32, vl);
            vint64m2_t vidx64 = __riscv_vsext_vf2_i64m2(vidx32, vl);
            vint64m2_t vidx1 = __riscv_vadd_vx_i64m2(vidx64, 1, vl);

            vint64m2_t vterm1 = __riscv_vadd_vv_i64m2(vdig64, vidx64, vl);
            if (sign < 0) {
                vterm1 = __riscv_vneg_v_i64m2(vterm1, vl);
            }

            vint64m2_t vterm2 = __riscv_vmul_vv_i64m2(vdig64, vidx1, vl);
            vterm2 = __riscv_vneg_v_i64m2(vterm2, vl);

            vbool32_t m_ge5 = __riscv_vmsge_vx_i32m1_b32(vdig32, 5, vl);
            vint64m2_t vterm = __riscv_vmerge_vvm_i64m2(vterm2, vterm1, m_ge5, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vterm, vl);

            steps_done += vl;
            i += (int)(vl * (size_t)stride);
        }

        (void)__riscv_vsetvl_e64m2(vlmax);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        long acc_vec = 0;
        __riscv_vse64_v_i64m1(&acc_vec, vred, 1);
        acc = (long long)acc_vec;
    }

    *score = acc;
    return count;
}
