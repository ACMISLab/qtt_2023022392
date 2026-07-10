/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4012
 * Dataset record id: teacher::codenet_9aaed4e8f29ae8da_variant_a::grounded_direct_v1
 * sample_id: codenet_9aaed4e8f29ae8da_variant_a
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
int fuse_mixed_radix_signal(const int *bases, int base_count, const int *weights, int weight_stride, int *out, int out_len)
{
    int i, j, k, l;
    int block, groups;
    long long even_sum = 0;

    if (bases == 0 || weights == 0 || out == 0 || base_count <= 0 || out_len <= 0 || weight_stride <= 0) {
        return 0;
    }

    for (i = 0; i < out_len; i++) {
        out[i] = 0;
    }

    block = out_len;
    groups = 1;

    for (i = 0; i < base_count; i++) {
        int base = bases[i];
        if (base <= 1) {
            continue;
        }
        if (block / base == 0) {
            break;
        }
        block /= base;

        for (j = 0; j < base && j < weight_stride; j++) {
            int w = weights[i * weight_stride + j];
            for (k = 0; k < groups; k++) {
                int start = k * block * base + j * block;
                for (l = 0; l < block; l++) {
                    int idx = start + l;
                    if (idx >= out_len) {
                        break;
                    }
                    if (((idx + i) & 1) == 0) {
                        out[idx] += w;
                    } else {
                        out[idx] -= w / (j + 1);
                    }
                }
            }
        }

        if (groups > out_len / base) {
            groups = out_len;
        } else {
            groups *= base;
        }
    }

    for (i = 0; i < out_len; i += 2) {
        even_sum += out[i];
    }

    return (int)(even_sum ^ (even_sum >> 32));
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_mixed_radix_signal(const int *bases, int base_count, const int *weights, int weight_stride, int *out, int out_len)
{
    int i, j, k;
    int block, groups;
    long long even_sum = 0;

    if (bases == 0 || weights == 0 || out == 0 || base_count <= 0 || out_len <= 0 || weight_stride <= 0) {
        return 0;
    }

    for (i = 0; i < out_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(out_len - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(out + i, vz, vl);
        i += (int)vl;
    }

    block = out_len;
    groups = 1;

    for (i = 0; i < base_count; i++) {
        int base = bases[i];
        if (base <= 1) {
            continue;
        }
        if (block / base == 0) {
            break;
        }
        block /= base;

        for (j = 0; j < base && j < weight_stride; j++) {
            int w = weights[i * weight_stride + j];
            int w_div = w / (j + 1);
            int add_plus = w;
            int add_minus = -w_div;

            for (k = 0; k < groups; k++) {
                int start = k * block * base + j * block;
                int len;
                int plus_first, minus_first;
                int plus_count, minus_count;
                int done;
                ptrdiff_t byte_stride = (ptrdiff_t)(2 * (int)sizeof(int));

                if (start >= out_len) {
                    break;
                }

                len = out_len - start;
                if (len > block) {
                    len = block;
                }
                if (len <= 0) {
                    continue;
                }

                plus_first = (((start + i) & 1) == 0) ? 0 : 1;
                plus_count = 0;
                if (plus_first < len) {
                    plus_count = 1 + (len - 1 - plus_first) / 2;
                }
                minus_count = len - plus_count;
                minus_first = 1 - plus_first;

                done = 0;
                while (done < plus_count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(plus_count - done));
                    int *ptr = out + start + plus_first + done * 2;
                    vint32m1_t vcur = __riscv_vlse32_v_i32m1(ptr, byte_stride, vl);
                    vint32m1_t vnew = __riscv_vadd_vx_i32m1(vcur, add_plus, vl);
                    __riscv_vsse32_v_i32m1(ptr, byte_stride, vnew, vl);
                    done += (int)vl;
                }

                done = 0;
                while (done < minus_count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(minus_count - done));
                    int *ptr = out + start + minus_first + done * 2;
                    vint32m1_t vcur = __riscv_vlse32_v_i32m1(ptr, byte_stride, vl);
                    vint32m1_t vnew = __riscv_vadd_vx_i32m1(vcur, add_minus, vl);
                    __riscv_vsse32_v_i32m1(ptr, byte_stride, vnew, vl);
                    done += (int)vl;
                }
            }
        }

        if (groups > out_len / base) {
            groups = out_len;
        } else {
            groups *= base;
        }
    }

    {
        const ptrdiff_t byte_stride = (ptrdiff_t)(2 * (int)sizeof(int));
        int remaining = (out_len + 1) >> 1;
        int offset = 0;

        size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vlse32_v_i32m1(out + offset * 2, byte_stride, vl);
            vint64m2_t vw = __riscv_vwadd_vx_i64m2(v, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vw, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        even_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    return (int)(even_sum ^ (even_sum >> 32));
}
