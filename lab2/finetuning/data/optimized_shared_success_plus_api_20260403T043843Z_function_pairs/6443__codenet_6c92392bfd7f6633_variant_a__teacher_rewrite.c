/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6443
 * Dataset record id: teacher::codenet_6c92392bfd7f6633_variant_a::profile_specialized_v1
 * sample_id: codenet_6c92392bfd7f6633_variant_a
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
int parse_strided_update_reduce(const char *post, int *buffer, int length, int stride, int cap) {
    if (!post || !buffer || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (cap < 0) {
        cap = 0;
    }

    int i = 0;
    int token_idx = 0;

    while (post[i] != '\0') {
        while (post[i] != '\0' && (post[i] < '0' || post[i] > '9')) {
            i++;
        }
        if (post[i] == '\0') {
            break;
        }

        int number = 0;
        while (post[i] >= '0' && post[i] <= '9') {
            int digit = post[i] - '0';
            if (number <= (2147483647 - digit) / 10) {
                number = number * 10 + digit;
            } else {
                number = 2147483647;
            }
            i++;
        }

        int slot = (token_idx * stride) % length;
        int current = buffer[slot];

        if ((number & 1) == 0) {
            int sum = current + number;
            buffer[slot] = (sum > cap) ? cap : sum;
        } else {
            buffer[slot] = (current > number) ? (current - number) : 0;
        }

        token_idx++;
    }

    int reduce = 0;
    int j = 0;
    while (j < length) {
        int idx = (j * stride) % length;
        if (buffer[idx] > 0) {
            reduce += buffer[idx];
        }
        j++;
    }

    return reduce;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_strided_update_reduce(const char *post, int *buffer, int length, int stride, int cap)
{
    if (!post || !buffer || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (cap < 0) {
        cap = 0;
    }

    int i = 0;
    int token_idx = 0;

    while (post[i] != '\0') {
        while (post[i] != '\0' && (post[i] < '0' || post[i] > '9')) {
            i++;
        }
        if (post[i] == '\0') {
            break;
        }

        int number = 0;
        while (post[i] >= '0' && post[i] <= '9') {
            int digit = post[i] - '0';
            if (number <= (2147483647 - digit) / 10) {
                number = number * 10 + digit;
            } else {
                number = 2147483647;
            }
            i++;
        }

        int slot = (token_idx * stride) % length;
        int current = buffer[slot];

        if ((number & 1) == 0) {
            int sum = current + number;
            buffer[slot] = (sum > cap) ? cap : sum;
        } else {
            buffer[slot] = (current > number) ? (current - number) : 0;
        }

        token_idx++;
    }

    int reduce = 0;

    if (stride == 1) {
        size_t vlmax = __riscv_vsetvlmax_e64m2();
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int j = 0;
        while (j < length) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(length - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(buffer + j, vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vpos = __riscv_vmerge_vxm_i32m1(v, 0, mpos, vl);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vpos, vl);
            vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, v64, vl);
            j += (int)vl;
        }

        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        int64_t tmp = 0;
        __riscv_vse64_v_i64m1(&tmp, red, 1);
        reduce = (int)tmp;
    } else {
        int j = 0;
        while (j < length) {
            int idx = (j * stride) % length;
            if (buffer[idx] > 0) {
                reduce += buffer[idx];
            }
            j++;
        }
    }

    return reduce;
}
