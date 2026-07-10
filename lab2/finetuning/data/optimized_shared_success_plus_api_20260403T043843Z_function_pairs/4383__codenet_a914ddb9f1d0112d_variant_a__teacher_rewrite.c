/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4383
 * Dataset record id: teacher::codenet_a914ddb9f1d0112d_variant_a::grounded_direct_v1
 * sample_id: codenet_a914ddb9f1d0112d_variant_a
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
int digit_stride_reduce(const char *digits, int *accum, int accum_len, int stride, int *search_space) {
    static const int fanout[10] = {0, 0, 3, 3, 3, 3, 3, 4, 3, 4};
    int i = 0;
    int pos = 0;
    int checksum = 0;
    const char *cp = digits;

    if (digits == 0 || accum == 0 || search_space == 0 || accum_len <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    *search_space = 1;
    while (i < accum_len) {
        accum[i] = 0;
        i++;
    }

    while (*cp != '\0') {
        unsigned char ch = (unsigned char)*cp;
        if (ch >= '0' && ch <= '9') {
            int d = (int)(ch - '0');
            int choices = fanout[d];

            if (choices > 0) {
                if (*search_space <= 2147483647 / choices) {
                    *search_space *= choices;
                } else {
                    *search_space = 2147483647;
                }

                int base = (pos * stride) % accum_len;
                int t = 0;
                while (t < choices) {
                    int idx = base + t * stride;
                    while (idx >= accum_len) {
                        idx -= accum_len;
                    }
                    accum[idx] += d + t + 1;
                    if (accum[idx] > checksum) {
                        checksum = accum[idx];
                    }
                    t++;
                }
            } else {
                accum[pos % accum_len] -= 1;
            }
        } else {
            accum[pos % accum_len] -= 2;
        }

        pos++;
        cp++;
    }

    i = 0;
    while (i < accum_len) {
        if (accum[i] > 0) {
            checksum += accum[i];
        } else {
            checksum -= accum[i];
        }
        i++;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_stride_reduce(const char *digits, int *accum, int accum_len, int stride, int *search_space)
{
    static const int fanout[10] = {0, 0, 3, 3, 3, 3, 3, 4, 3, 4};
    int i = 0;
    int pos = 0;
    int checksum = 0;
    const char *cp = digits;

    if (digits == 0 || accum == 0 || search_space == 0 || accum_len <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    *search_space = 1;

    while (i < accum_len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(accum_len - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(accum + i, vzero, vl);
        i += (int)vl;
    }

    while (*cp != '\0') {
        unsigned char ch = (unsigned char)*cp;
        if (ch >= '0' && ch <= '9') {
            int d = (int)(ch - '0');
            int choices = fanout[d];

            if (choices > 0) {
                if (*search_space <= 2147483647 / choices) {
                    *search_space *= choices;
                } else {
                    *search_space = 2147483647;
                }

                int base = (pos * stride) % accum_len;
                for (int t = 0; t < choices; ++t) {
                    int idx = base + t * stride;
                    while (idx >= accum_len) {
                        idx -= accum_len;
                    }
                    int value = (accum[idx] += d + t + 1);
                    if (value > checksum) {
                        checksum = value;
                    }
                }
            } else {
                accum[pos % accum_len] -= 1;
            }
        } else {
            accum[pos % accum_len] -= 2;
        }

        pos++;
        cp++;
    }

    if (accum_len > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)accum_len);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        i = 0;
        while (i < accum_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(accum_len - i));
            vint32m1_t vcur = __riscv_vle32_v_i32m1(accum + i, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vcur, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vcur, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vcur, vneg, mneg, vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vabs, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t abs_sum = 0;
        __riscv_vse32_v_i32m1(&abs_sum, vred, 1);
        checksum += (int)abs_sum;
    }

    return checksum;
}
